import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train


def init_factored(model, target=0.02):
    """W_UK @ W_DKV replaces one matrix, so the PRODUCT should start at the usual std of 0.02.
    Two factors at 0.02 each would give 0.02**2 * sqrt(latent), several times too small."""
    for b in model.blocks:
        std = (target / b.att.W_DKV.weight.shape[0] ** 0.5) ** 0.5
        for w in (b.att.W_DKV, b.att.W_UK, b.att.W_UV):
            torch.nn.init.normal_(w.weight, std=std)


def run(m, lab, steps=600):
    data, dim, heads, layers = Chars(lab.device), 256, 8, 4
    n = lab.steps(steps)
    gqa, mine = lab.load("b4_gqa")
    lab.chart("trade", "Loss against cache size", "KV cache, bytes per token (log scale)", "final validation loss", kind="scatter", logx=True)
    lab.chart("val", "Validation loss while training", "step", "nats per character")
    kinds = [("GQA", g) for g in (8, 2, 1)] + [("MLA", c) for c in (64, 32, 16, 8)]
    loss, size = {}, {}
    for i, (kind, p) in enumerate(kinds):
        name = f"GQA, {p} group{'s' * (p > 1)}" if kind == "GQA" else f"MLA, latent {p}"
        lab.status(f"Training {name}", i / len(kinds))
        lab.seed(0)
        if kind == "GQA":
            attn = lambda _: gqa.GroupedQueryAttention(dim, dim, heads, p)
        else:
            attn = lambda _: m.MultiHeadLatentAttention(dim, dim, heads, p)
        model = GPT(data.vocab, dim, layers, heads, 128, attn=attn).to(lab.device)
        if kind == "MLA":
            init_factored(model)
        show = (lambda s, v, t: lab.point("val", name, s, v)) if (kind, p) in (("GQA", 8), ("MLA", 64), ("MLA", 8)) else None
        loss[kind, p] = train(model, data, n, eval_every=max(1, n // 10), on_eval=show)
        model.reset_cache()
        model.eval()
        with torch.no_grad():
            model(data.val[None, :10], use_cache=True)
        kept = sum(t.numel() for b in model.blocks for t in ((b.att.cache_k, b.att.cache_v) if kind == "GQA" else (b.att.cache_c,)))
        size[kind, p] = kept / 10 * 2  # measured count, at 2 bytes per value
        lab.point("trade", kind, size[kind, p], loss[kind, p])
        lab.metric(name, loss[kind, p], "nats", f"{size[kind, p]:.0f} bytes per token")
    v3 = m.v3_cache_bytes(61, 512, 64, 2)
    mha = 2 * 61 * 128 * 128 * 2
    lab.metric("DeepSeek V3 cache", v3 / 1024, "KiB per token", f"Plain multi-head attention would need {mha / 1024:,.0f} KiB.")
    lab.answer("ratio", mha / v3)
    lab.answer("gap", loss["MLA", 8] - loss["MLA", 64])
    ok = [p for p in (32, 16, 8) if size["MLA", p] <= size["GQA", 1] / 2 and loss["MLA", p] < loss["GQA", 8] + 0.1]
    best = min(ok) if ok else None
    lab.goal(bool(ok), f"Latent {best}: {size['GQA', 8] / size['MLA', best]:.0f}× less cache than 8 groups, {loss['MLA', best] - loss['GQA', 8]:+.3f} nats." if ok else "No latent size met both limits.")
