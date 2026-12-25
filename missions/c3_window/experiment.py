import torch
from lab.gpt import GPT
from lab.recall import Overwrite, accuracy_by_distance, fit


def cache_tokens(n_layers, local_per_global, window, context, is_global):
    return sum(context if is_global(i, local_per_global) else min(context, window) for i in range(n_layers))


def run(m, lab, window=8):
    lab.chart("dist", "Recall by distance", "tokens since the value was written", "accuracy, %", ref={"y": 12.5, "label": "guessing"}, logx=True)
    lab.chart("grow", "Gemma 3 27B layout: tokens kept in the cache", "context length", "token slots, all 62 layers", logx=True, logy=True, note="Computed from your is_global(), window 1,024.")
    for c in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
        for name, r in (("all global", 0), ("5:1 mix", 5)):
            lab.point("grow", name, c, cache_tokens(62, r, 1024, c, m.is_global))
    save = 62 * 32768 / cache_tokens(62, 5, 1024, 32768, m.is_global)

    dim, L, steps = 128, 3, lab.steps(1000)
    edges = [1, 4, 8, 16, 24, 32, 64, 128]
    far, kept = {}, {}
    plans = (("all global", 0), ("2:1 mix", 2), ("window only", None))
    for j, (name, r) in enumerate(plans):
        lab.status(f"Training on the recall task: {name}", j / 3)
        lab.seed(0)
        task = Overwrite(16, 8, 128, device=lab.device)
        glob = lambda i: r is not None and m.is_global(i, r)
        model = GPT(task.vocab, dim, L, 4, task.ctx, attn=lambda i: m.SlidingWindowAttention(dim, dim, 4, None if glob(i) else window)).to(lab.device)
        fit(model, task, steps, lr=2e-3, bs=128, curriculum=True)
        acc = accuracy_by_distance(model, task, edges)
        for lo, a in zip(edges, acc):
            lab.point("dist", name, lo, 100 * a)
        far[name] = 100 * accuracy_by_distance(model, task, [32, 128])[0]
        model.reset_cache()
        model.eval()
        with torch.no_grad():
            x, _ = task.batch(1)
            model(x, use_cache=True)
        kept[name] = sum(b.att.cache_k.shape[2] for b in model.blocks)
        lab.metric(name, far[name], "%", f"recall from 32+ tokens ago; {kept[name]} token slots cached after 128 tokens")
    lab.answer("save", save)
    lab.answer("far", far["window only"])
    lab.metric("Gemma 3 layout at 32K", save, "× smaller cache")
    lab.goal(far["2:1 mix"] >= 80 and kept["2:1 mix"] < kept["all global"] / 2, f"2:1 mix: {far['2:1 mix']:.0f}% far recall with {100 * kept['2:1 mix'] / kept['all global']:.0f}% of the cache.")
