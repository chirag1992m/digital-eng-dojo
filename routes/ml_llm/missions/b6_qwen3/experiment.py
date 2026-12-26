import time
import torch
import torch.nn.functional as F
from lab.data import _text
from lab.hub import fetch, read_safetensors
from lab.train import sync

REPO = "Qwen/Qwen3-0.6B-Base"


@torch.inference_mode()
def loss(net, windows):
    tot = 0.0
    for w in windows.split(4):
        tot += F.cross_entropy(net(w[:, :-1]).float().flatten(0, 1), w[:, 1:].flatten(), reduction="sum").item()
    return tot / windows[:, 1:].numel()


def run(m, lab):
    from tokenizers import Tokenizer
    path, tj = fetch(REPO, "model.safetensors", lab), fetch(REPO, "tokenizer.json", lab)
    lab.status("Loading 0.6B weights into your class")
    tok = Tokenizer.from_file(str(tj)).compile()
    dt = torch.bfloat16 if lab.device_info.get("bf16") else (torch.float16 if lab.device != "cpu" else torch.float32)
    with torch.device(lab.device):
        net = m.Qwen3(m.QWEN3_06B).to(dt).eval()
    file = read_safetensors(path)
    nm, own = m.name_map(28), dict(net.named_parameters())
    with torch.no_grad():
        for ours, theirs in nm.items():
            if own[ours].shape != file[theirs].shape:
                raise ValueError(f"{ours} is {tuple(own[ours].shape)}, but {theirs} is {tuple(file[theirs].shape)}")
            own[ours].copy_(file[theirs])
    left = set(file) - set(nm.values()) - {"lm_head.weight"}
    lab.metric("Tensors loaded", len(nm), "", f"{len(left)} in the file not used")

    ids = torch.tensor(tok.encode(_text()[-60_000:]).ids, device=lab.device)
    L = 512
    win = ids[: 12 * (L + 1)].view(12, L + 1)
    base = loss(net, win)
    lab.metric("Loss with real weights", base, "nats per token")

    # generation, with and without the cache
    prompt = "The three ideas that made transformer inference cheaper are"
    x = torch.tensor([tok.encode(prompt).ids], device=lab.device)

    @torch.inference_mode()
    def gen(n, cache):
        net.reset_cache()
        idx, inp = x, x
        for _ in range(n):
            nxt = net(inp, use_cache=True)[:, -1].argmax(-1, keepdim=True) if cache else net(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], 1)
            inp = nxt
        net.reset_cache()
        return idx

    gen(8, True)
    lab.text("Greedy continuation from your implementation", tok.decode(gen(90, True)[0].tolist()))
    lab.chart("tps", "Time for one more token", "tokens already in the context", "milliseconds", logx=True)
    ctx_lens = (128, 512, 1024) if lab.device == "cpu" else (128, 512, 1024, 2048, 3500)
    for n in ctx_lens:
        for name, c in (("KV cache", True), ("recompute everything", False)):
            best = 1e9
            with torch.inference_mode():
                net.reset_cache()
                if c:
                    net(ids[None, :n], use_cache=True)
                for r in range(4):
                    sync(lab.device); t = time.time()
                    if c:
                        net(ids[None, n + r:n + r + 1], use_cache=True)[:, -1].argmax().item()
                    else:
                        net(ids[None, :n + 1])[:, -1].argmax().item()
                    best = min(best, time.time() - t)
                net.reset_cache()
            lab.point("tps", name, n, 1000 * best)

    # surgery
    lab.chart("layers", "Delete one layer: how much worse?", "layer", "extra nats per token", kind="scatter")
    blocks, hurt = net.blocks, []
    for i in range(28):
        lab.status(f"Deleting layer {i}", i / 28)
        net.blocks = torch.nn.ModuleList(b for j, b in enumerate(blocks) if j != i)
        hurt.append(loss(net, win) - base)
        lab.point("layers", "one layer removed", i, hurt[-1])
    net.blocks = blocks

    lab.chart("parts", "Change one detail in the finished model", "", "nats per token", kind="bar", ref={"y": base, "label": "as trained"})
    old = net.cfg["rope_base"]
    res = {}
    for b in (1_000_000.0, 100_000.0, 10_000.0):
        net.cfg = {**net.cfg, "rope_base": b}
        res[b] = loss(net, win)
        lab.bar("parts", f"RoPE base {b:,.0f}", res[b])
    net.cfg = {**net.cfg, "rope_base": old}
    keep = [(b.att.q_norm, b.att.k_norm) for b in net.blocks]
    for b in net.blocks:
        b.att.q_norm = b.att.k_norm = torch.nn.Identity()
    noqk = loss(net, win)
    lab.bar("parts", "QK-Norm removed", noqk)
    for b, (q, k) in zip(net.blocks, keep):
        b.att.q_norm, b.att.k_norm = q, k

    w = max(range(28), key=lambda i: hurt[i])
    lab.answer("kv", 2 * 28 * 8 * 128 * 2 / 1024)
    lab.answer("worst", "The first layer" if w == 0 else "The last layer" if w == 27 else "One in the middle (10 to 18)" if 10 <= w <= 18 else f"Layer {w}")
    lab.answer("theta", res[10_000.0] - base)
    lab.answer("qk", noqk - base)
    lab.goal(base < 4, f"{base:.2f} nats per token on Shakespeare, held to 512-token windows.")
