import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train


def run(m, lab, seeds=1):
    data, dim, heads, layers = Chars(lab.device), 256, 8, 4
    steps, groups = lab.steps(800), [8, 4, 2, 1]
    lab.chart("val", "Validation loss while training", "step", "nats per character")
    lab.chart("trade", "What the cache costs you", "KV cache, bytes per token", "final validation loss", kind="scatter")
    lab.chart("cache", "KV cache per token", "KV groups", "bytes", kind="bar")
    loss, size = {}, {}
    for i, g in enumerate(groups):
        runs = []
        for seed in range(seeds):
            lab.status(f"Training with {g} KV groups, seed {seed + 1} of {seeds}", (i + seed / seeds) / len(groups))
            lab.seed(seed)
            model = GPT(data.vocab, dim, layers, heads, 128, attn=lambda _: m.GroupedQueryAttention(dim, dim, heads, g)).to(lab.device)
            cb = (lambda s, v, t: lab.point("val", f"{g} groups", s, v)) if seed == 0 else None
            runs.append(train(model, data, steps, seed=seed, eval_every=max(1, steps // 10), on_eval=cb))
        # measured on the real cache, then expressed at 2 bytes per value (bf16)
        model.eval()
        model.reset_cache()
        with torch.no_grad():
            model(data.val[None, :10], use_cache=True)
        size[g] = sum(b.att.cache_k.numel() + b.att.cache_v.numel() for b in model.blocks) / 10 * 2
        loss[g] = sum(runs) / len(runs)
        for r in runs:
            lab.point("trade", f"{g} groups", size[g], r)
        lab.bar("cache", g, size[g])
    lab.metric("Llama 3 8B cache", 2 * 32 * 8 * 128 * 2 / 1024, "KiB per token", "2 × 32 layers × 8 groups × 128 × 2 bytes. The gallery lists 128 KiB.")
    lab.metric("1 group instead of 8", loss[1] - loss[8], "nats worse")
    lab.answer("ratio", 32 / 8)
    lab.answer("mqa", max(0.0, loss[1] - loss[8]))
    best = min(loss[g] for g in (2, 1))
    lab.goal(best - loss[8] < 0.05, f"4× or 8× less cache costs {best - loss[8]:+.3f} nats.")
