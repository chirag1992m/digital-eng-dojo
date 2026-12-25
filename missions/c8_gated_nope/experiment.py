import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.recall import Recall, accuracy, fit
from lab.train import autocast, train


@torch.no_grad()
def peak_activation(model, data):
    was = model.training
    model.eval()
    acts = []
    hooks = [b.register_forward_hook(lambda mod, inp, out: acts.append(out.detach().abs().max().item())) for b in model.blocks]
    x, _ = data.batch("val", 32, 128, torch.Generator().manual_seed(7))
    with autocast(data.val.device.type):
        model(x)
    for h in hooks:
        h.remove()
    model.train(was)
    return max(acts) if acts else 0.0


def run(m, lab, rope_per_nope=3, high_lr=0.015):
    dev = lab.device
    data = Chars(dev)
    dim, layers, heads = 192, 4, 6
    lm_steps = lab.steps(500)

    lab.chart("lm", f"Shakespeare validation loss at high LR ({high_lr:g})", "step", "nats per character")
    lab.chart("bar", "Final Shakespeare loss: normal (3e-3) vs high LR", "variant", "nats per character", kind="bar")
    lab.chart("recall", "Key-value recall trained at gap 24, tested at longer gaps", "filler gap (tokens)", "accuracy, %", ref={"y": 12.5, "label": "guessing"})

    plans = [
        ("RoPE (ungated)", lambda i: m.GatedAttention(dim, dim, heads, use_rope=True, gated=False)),
        ("RoPE + gate", lambda i: m.GatedAttention(dim, dim, heads, use_rope=True, gated=True)),
        (f"{rope_per_nope}:1 RoPE/NoPE + gate", lambda i: m.GatedAttention(dim, dim, heads, use_rope=not m.is_nope_layer(i, rope_per_nope), gated=True)),
        ("All NoPE + gate", lambda i: m.GatedAttention(dim, dim, heads, use_rope=False, gated=True)),
    ]

    val, spikes = {}, {}
    total_lm = len(plans) * 2
    idx = 0
    for name, mk in plans:
        for tag, lr in (("normal", 3e-3), ("high", high_lr)):
            lab.status(f"Shakespeare: {name} (lr={lr:g})", 0.65 * idx / total_lm)
            idx += 1
            lab.seed(0)
            model = GPT(data.vocab, dim, layers, heads, 128, attn=mk, pos="none").to(dev)
            cb = (lambda s, l, t, nm=name: lab.point("lm", nm, s, min(l, 6.0))) if tag == "high" else None
            v = train(model, data, lm_steps, lr=lr, bs=64, ctx=128, eval_every=max(1, lm_steps // 10), on_eval=cb)
            val[name, tag] = v
            lab.bar("bar", name, v, f"lr {lr:g}")
            if tag == "high":
                spikes[name] = peak_activation(model, data)
        lab.metric(name, val[name, "high"], f"nats (lr {high_lr:g})", f"{val[name, 'normal']:.3f} at 3e-3, peak |h| = {spikes[name]:.0f}")

    # Part 2: Long-range recall extrapolation (train gap 24, test gaps 24, 96, 192)
    tr_task = Recall(n_pairs=6, gap=24, n_keys=12, n_vals=8, n_ask=16, device=dev)
    gaps = (24, 96, 192)
    te_tasks = [Recall(n_pairs=6, gap=g, n_keys=12, n_vals=8, n_ask=16, device=dev) for g in gaps]
    rec_plans = [
        ("All RoPE", lambda i: m.GatedAttention(128, 128, 4, use_rope=True, gated=True, max_len=512, theta=100.0)),
        (f"{rope_per_nope}:1 RoPE/NoPE", lambda i: m.GatedAttention(128, 128, 4, use_rope=not m.is_nope_layer(i, rope_per_nope), gated=True, max_len=512, theta=100.0)),
        ("All NoPE", lambda i: m.GatedAttention(128, 128, 4, use_rope=False, gated=True, max_len=512, theta=100.0)),
    ]
    rec = {}
    for k, (name, mk) in enumerate(rec_plans):
        lab.status(f"Recall extrapolation: {name}", 0.65 + 0.35 * k / len(rec_plans))
        lab.seed(0)
        net = GPT(tr_task.vocab, 128, 4, 4, 512, attn=mk, pos="none").to(dev)
        fit(net, tr_task, lab.steps(400), lr=3e-3, bs=128)
        for g, t in zip(gaps, te_tasks):
            a = 100.0 * accuracy(net, t, batches=8)
            rec[name, g] = a
            lab.point("recall", name, g, a)
        lab.metric(f"Recall at gap 192 ({name})", rec[name, 192], "%", f"gap 24: {rec[name, 24]:.0f}%")

    gain = val["RoPE (ungated)", "high"] - val["RoPE + gate", "high"]
    lab.metric("High-LR gain from gate", gain, "nats", f"peak |h|: {spikes['RoPE (ungated)']:.0f} → {spikes['RoPE + gate']:.0f}")
    lab.answer("gate_gain", gain)
    lab.answer("nope_far", rec["All NoPE", 192])
    lab.goal(gain > 0.01 and rec["All NoPE", 192] - rec["All RoPE", 192] >= 50.0,
             f"Gate gained {gain:+.3f} nats at high LR; All NoPE reached {rec['All NoPE', 192]:.0f}% vs {rec['All RoPE', 192]:.0f}% for All RoPE at gap 192.")
