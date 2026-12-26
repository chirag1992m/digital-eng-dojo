import time
import torch
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train, sync, autocast


def run(m, lab, batch=8):
    dim, heads, layers = 768, 12, 12
    lengths = [64, 128, 256, 512, 1024, 2048]
    if lab.device == "cpu":
        dim, layers, lengths = 256, 4, lengths[:4]
    elif lab.device == "mps":
        lengths = lengths[:5] if batch <= 8 else lengths[:4]
    elif lab.vram_gb is not None and lab.vram_gb < 12:
        if lab.vram_gb < 8:
            dim, heads, layers = 512, 8, 8
        lengths = lengths[:5] if batch <= 8 else lengths[:4]
    elif batch > 8:
        lengths = lengths[:5]  # uncached attention matrices at L=2048, batch=32 exceed 24 GB
    lab.chart("ms", "Time for the next token", "tokens already in the sequence", "milliseconds", logx=True, logy=True)
    lab.chart("mem", "What you pay for it", "tokens already in the sequence", "cache size, MB for the batch")

    lab.status("Checking that a trained model writes the same text both ways", 0.05)
    data = Chars(lab.device)
    lab.seed(0)
    small = GPT(data.vocab, 192, 4, 6, 256, attn=lambda i: m.MultiHeadAttention(192, 192, 256, 6)).to(lab.device)
    train(small, data, lab.steps(500), lr=3e-3, bs=32, ctx=256)
    start = torch.tensor([data.encode("ROMEO:\n")], device=lab.device)
    cached = m.generate(small, start, 200)
    plain = start
    with torch.no_grad():
        for _ in range(200):
            plain = torch.cat([plain, small(plain)[:, -1].argmax(-1, keepdim=True)], 1)
    same = torch.equal(cached, plain)
    lab.text("Greedy sample, with your cache", data.decode(cached[0]))
    del small

    lab.status("Timing a GPT-2 small sized model", 0.4)
    top = lengths[-1] + 8
    model = GPT(50257, dim, layers, heads, top, attn=lambda i: m.MultiHeadAttention(dim, dim, top, heads)).to(lab.device).eval()
    idx = torch.randint(50257, (batch, top), device=lab.device)

    @torch.inference_mode()
    def best(f, n=12):
        t = []
        for _ in range(n):
            sync(lab.device)
            a = time.perf_counter()
            f()
            sync(lab.device)
            t.append(time.perf_counter() - a)
        return 1000 * min(t)

    ratio = {}
    with autocast(lab.device), torch.inference_mode():
        for i, L in enumerate(lengths):
            lab.status(f"{L} tokens of context", 0.45 + 0.5 * i / len(lengths))
            model(idx[:, :8])
            slow = best(lambda: model(idx[:, :L + 1]))
            model.reset_cache()
            model(idx[:, :L], use_cache=True)
            keep = [(b.att.cache_k, b.att.cache_v, b.att.ptr_current_pos) for b in model.blocks]

            def step():
                for b, (k, v, p) in zip(model.blocks, keep):
                    b.att.cache_k, b.att.cache_v, b.att.ptr_current_pos = k, v, p
                model.current_pos = L
                model(idx[:, L:L + 1], use_cache=True)
            fast = best(step, 25)
            mem = sum(k.numel() * k.element_size() * 2 for k, _, _ in keep) / 1e6
            lab.point("ms", "recompute everything", L, slow)
            lab.point("ms", "your cache", L, fast)
            lab.point("mem", "KV cache", L, mem)
            ratio[L] = (slow, fast)
    L = 1024 if 1024 in ratio else lengths[-1]
    slow, fast = ratio[L]
    lab.metric(f"Speed-up at {L} tokens", slow / fast, "×", f"{slow:.1f} ms against {fast:.1f} ms per token")
    lab.metric(f"Speed-up at {lengths[0]} tokens", ratio[lengths[0]][0] / ratio[lengths[0]][1], "×")
    lab.metric("Work avoided", L + 1, "× fewer tokens processed", "The measured speed-up is far smaller. See the debrief.")
    lab.answer("speedup", slow / fast)
    lab.goal(same and slow / fast > 1.5, f"Same text: {'yes' if same else 'no'}. {slow / fast:.1f}× faster at {L} tokens.")
