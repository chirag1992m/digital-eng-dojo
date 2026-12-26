import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import autocast, lm_loss, train


def run(m, lab, ns_steps=5):
    data = Chars(lab.device)
    steps = lab.steps(500)
    lab.chart("lr", "Final loss at each learning rate", "learning rate", "validation loss, nats", logx=True, note="Same model, same batches, same schedule. The two rates do not mean the same thing, so compare the best points.")
    lab.chart("val", "Best run of each optimiser", "step", "nats per character")
    build = lambda: (lab.seed(0), GPT(data.vocab, 256, 4, 8, 128).to(lab.device))[1]
    best = {}
    plans = [("AdamW", r) for r in (1.5e-3, 3e-3, 5e-3)] + [("Muon", r) for r in (0.01, 0.02, 0.05)]
    for i, (name, lr) in enumerate(plans):
        lab.status(f"{name}, lr {lr}", i / len(plans))
        model, curve = build(), []
        if name == "AdamW":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
        else:
            hidden, rest = m.split_params(model)
            opt = [m.Muon(hidden, lr=lr, ns_steps=ns_steps), torch.optim.AdamW(rest, lr=3e-3, weight_decay=0.05, betas=(0.9, 0.95))]
        v = train(model, data, steps, opt=opt, eval_every=max(1, steps // 12), on_eval=lambda s, l, t: curve.append((s, l)))
        lab.point("lr", name, lr, v)
        if name not in best or v < best[name][0]:
            best[name] = (v, lr, curve, model)
    for name, (v, lr, curve, _) in best.items():
        for s, l in curve:
            lab.point("val", f"{name}, lr {lr}", s, l)
        lab.metric(name, v, "nats", f"at lr {lr}")

    lab.status("Looking inside one update", 0.97)
    model = best["AdamW"][3]
    model.zero_grad()
    with autocast(lab.device):
        loss = lm_loss(model, *data.batch("train", 64, 128))
    loss.backward()
    G = model.blocks[1].att.out_proj.weight.grad.float()
    lab.chart("sv", "Singular values of one update (largest = 1)", "direction, sorted", "size", logy=True)
    raw = torch.linalg.svdvals(G)
    ns = torch.linalg.svdvals(m.newton_schulz(G, ns_steps).float())
    for i in range(0, 256, 5):
        lab.point("sv", "raw gradient", i + 1, raw[i] / raw[0])
        lab.point("sv", "after Newton-Schulz", i + 1, ns[i] / ns[0])
    energy = 100 * (raw[:10] ** 2).sum() / (raw ** 2).sum()
    lab.metric("Energy in the top 10 of 256 directions", energy, "%", "raw gradient of one attention output matrix")
    gain = best["AdamW"][0] - best["Muon"][0]
    lab.answer("gain", gain)
    lab.answer("energy", energy)
    lab.goal(gain >= 0.05, f"Muon is {gain:+.3f} nats ahead.")
