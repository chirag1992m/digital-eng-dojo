import torch
import torch.nn.functional as F
from lab.beyond import Encoder, fit, tables
from lab.harness import ROOT, load_module
from lab.train import autocast

CAUSE = "The model embedded the unmasked test labels during forward"


def run(m, lab, outlier=50):
    good = load_module(ROOT / "missions" / "f7_incident" / "solution.py", "f7_healthy")
    dev, n_tr, n_te, feats, dim = lab.device, 48, 32, 6, 96
    steps = lab.steps(1200)
    lab.seed(99)
    val_x, val_y = tables(64, n_tr + n_te, feats, dev)

    lab.chart("val", "Offline notebook (real y passed) vs production (test labels hidden)", "step", "accuracy, %", ref={"y": 50, "label": "guessing"})
    lab.chart("serve", "Serving checks at the end of training", "check", "accuracy, %", kind="bar", ref={"y": 50, "label": "guessing"})

    @torch.no_grad()
    def eval_acc(net, x, y, hide_test=True):
        net.eval()
        yin = y.clone()
        if hide_test:
            yin[:, n_tr:] = net.classes
        with autocast(dev):
            p = net(x, yin, n_tr).argmax(-1)
        net.train()
        return 100.0 * (p == y[:, n_tr:]).float().mean().item()

    @torch.no_grad()
    def batch_drift(net):
        net.eval()
        yin = val_y[:16].clone()
        yin[:, n_tr:] = net.classes
        x = val_x[:16]
        with autocast(dev):
            b_logits = net(x, yin, n_tr)[:, 0].float()
            s_logits = net(x[:, :n_tr + 1], yin[:, :n_tr + 1], n_tr)[:, 0].float()
        net.train()
        return (b_logits - s_logits).abs().max().item()

    for idx, (name, mod) in enumerate((("this code", m), ("healthy", good))):
        lab.status(f"Training {name}", idx / 2)
        lab.seed(0)
        net = mod.TableModel(Encoder(dim, 3, 4), feats, dim).to(dev)

        def step_loss(s):
            x, y = tables(32, n_tr + n_te, feats, dev)
            return F.cross_entropy(net(x, y, n_tr).float().flatten(0, 1), y[:, n_tr:].flatten())

        def on_step(s, _):
            lab.point("val", f"{name} (offline notebook)", s, eval_acc(net, val_x, val_y, hide_test=False))
            lab.point("val", f"{name} (production)", s, eval_acc(net, val_x, val_y, hide_test=True))

        fit(net.parameters(), step_loss, steps, dev, lr=1e-3, on_step=on_step)

        off = eval_acc(net, val_x, val_y, hide_test=False)
        prod = eval_acc(net, val_x, val_y, hide_test=True)
        # Serving check with one corrupted outlier query in the test batch
        xo = val_x.clone()
        xo[:, -1] += outlier * xo[:, :n_tr].std(1)
        # Measure accuracy on the OTHER (clean) test rows
        net.eval()
        yin = val_y.clone()
        yin[:, n_tr:] = net.classes
        with torch.no_grad(), autocast(dev):
            po = net(xo, yin, n_tr)[:, :-1].argmax(-1)
        out_acc = 100.0 * (po == val_y[:, n_tr:-1]).float().mean().item()
        drift = batch_drift(net)

        lab.bar("serve", "Offline notebook", off, name)
        lab.bar("serve", "Production", prod, name)
        lab.bar("serve", f"With 1 outlier ({outlier}σ)", out_acc, name)
        lab.metric(f"{name}: offline / production", f"{off:.1f}% / {prod:.1f}%", "", f"single-vs-batch logit drift: {drift:.3f}")

    lab.answer("cause", CAUSE)
