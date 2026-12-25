import time
import torch
from lab.deltanet import parallel_scan
from lab.gpt import FastAttention, GPT
from lab.recall import Overwrite, fit
from lab.train import sync


def best_ms(f, dev, n=100):
    t = []
    for _ in range(n):
        sync(dev)
        s = time.perf_counter()
        f()
        sync(dev)
        t.append(time.perf_counter() - s)
    return 1000 * min(t)


def run(m, lab, head_dim=16):
    dev = lab.device
    lab.seed(0)
    # 1. decoding cost at growing context
    lab.chart("time", "Time for one new token, one layer", "tokens already in context", "milliseconds (best of 100)", logx=True, logy=True)
    lab.chart("mem", "Memory for the past, one layer", "tokens already in context", "KiB per sequence, 16-bit", logx=True, logy=True)
    gqa, _ = lab.load("b4_gqa")
    dim, heads, bs = 512, 8, 8
    att = gqa.GroupedQueryAttention(dim, dim, heads, heads).to(dev).eval()
    net = m.GatedDeltaNet(dim, dim, heads).to(dev).eval()
    x, ms = torch.randn(bs, 1, dim, device=dev), {}
    sizes = [256, 1024, 4096, 16384, 65536]
    with torch.no_grad():
        for n in sizes:
            lab.status(f"Timing one token after {n:,}", 0.02)
            K = torch.randn(bs, heads, n, dim // heads, device=dev)

            def step():
                att.cache_k, att.cache_v = K, K
                att(x, use_cache=True)

            net.state = torch.randn(bs, heads, dim // heads, dim // heads, device=dev)
            step(); net(x, use_cache=True)
            ms["a", n], ms["d", n] = best_ms(step, dev), best_ms(lambda: net(x, use_cache=True), dev)
            lab.point("time", "attention with KV cache", n, ms["a", n])
            lab.point("time", "gated delta state", n, ms["d", n])
            lab.point("mem", "attention with KV cache", n, 2 * heads * n * (dim // heads) * 2 / 1024)
            lab.point("mem", "gated delta state", n, heads * (dim // heads) ** 2 * 2 / 1024)
            del K
    att.reset_cache()
    ratio = ms["a", 65536] / ms["a", 256]
    lab.metric("Attention, 256 → 65,536 tokens", ratio, "× slower per token")
    lab.metric("Delta state, 256 → 65,536 tokens", ms["d", 65536] / ms["d", 256], "× slower per token")

    # 2. what the state can hold. Training uses a parallel form of the same recurrence; first show that it is the same.
    class Trainable(m.GatedDeltaNet):
        def scan(self, q, k, v, alpha, beta, S):
            return parallel_scan(q, k, v, alpha, beta, self.delta), S

    a = m.GatedDeltaNet(64, 64, 4).to(dev)
    z = torch.randn(2, 64, 64, device=dev)
    slow = a(z)
    a.__class__ = Trainable
    diff = (a(z) - slow).abs().max().item()
    lab.metric("Your loop against the parallel form", diff, "largest difference", "The recall models below train with the parallel form, which is one triangular solve instead of a loop.")

    lab.chart("cap", "Recall of the latest value, one layer", "number of different keys in use", "accuracy, %", ref={"y": 12.5, "label": "guessing"}, note=f"4 heads with {head_dim}-dimensional keys. 192 tokens, 8 possible values.")
    heads, dim = 4, 4 * head_dim
    kinds = (("softmax attention", lambda i: FastAttention(dim, heads)),
             ("gated delta rule", lambda i: Trainable(dim, dim, heads)),
             ("plain sum", lambda i: Trainable(dim, dim, heads, delta=False, decay=False)))
    acc, todo = {}, [8, 24, 48, 64]
    for i, keys in enumerate(todo):
        task = Overwrite(keys, 8, 192, device=dev)
        for name, mk in kinds:
            lab.status(f"{keys} keys: {name}", 0.1 + 0.9 * i / len(todo))
            lab.seed(0)
            model = GPT(task.vocab, dim, 1, heads, task.ctx, attn=mk).to(dev)
            acc[name, keys] = 100 * fit(model, task, lab.steps(500), lr=4e-3, bs=128, curriculum=True)
            lab.point("cap", name, keys, acc[name, keys])
    for name, _ in kinds:
        lab.metric(f"48 keys, {name}", acc[name, 48], "%")
    lab.answer("speed", ratio)
    lab.answer("additive", acc["plain sum", 48])
    g = acc["gated delta rule", 48] - acc["plain sum", 48]
    lab.goal(g >= 30, f"Delta rule {acc['gated delta rule', 48]:.0f}%, plain sum {acc['plain sum', 48]:.0f}%: {g:+.0f} points.")
