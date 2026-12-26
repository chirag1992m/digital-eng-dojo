import contextlib, math, time
import torch
import torch.nn.functional as F


_BF16_CUDA = None


def _cuda_bf16():
    global _BF16_CUDA
    if _BF16_CUDA is None:
        _BF16_CUDA = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return _BF16_CUDA


def autocast(device):
    d = str(device)
    if d.startswith("cuda") and _cuda_bf16():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if d.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.autocast("xpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sync(device):
    d = str(device)
    if d.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(d)
    elif d.startswith("mps") and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif d.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


def lm_loss(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


@torch.no_grad()
def val_loss(model, data, bs=64, ctx=128, batches=8, seed=1234):
    """Same held-out windows every time, so runs are comparable."""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    dev = data.val.device
    with autocast(dev.type):
        out = sum(lm_loss(model, *data.batch("val", bs, ctx, g)).item() for _ in range(batches)) / batches
    model.train(was)
    return out


def train(model, data, steps, lr=2e-3, bs=64, ctx=128, warmup=0.05, min_lr=0.1, clip=1.0, wd=0.05,
          opt=None, eval_every=None, on_eval=None, on_step=None, seed=0, aux_weight=0.0, loss_fn=lm_loss):
    """AdamW with warmup and cosine decay unless `opt` is given. Returns the last validation loss.
    on_eval(step, val_loss, seconds) and on_step(step, train_loss) are optional callbacks."""
    dev = data.train.device
    opts = opt if isinstance(opt, (list, tuple)) else [opt or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))]
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    g = torch.Generator().manual_seed(seed)
    model.train()
    eval_every = eval_every or max(1, steps // 10)
    t0, last, spent = time.time(), float("nan"), 0.0
    for s in range(steps):
        w = max(1, int(warmup * steps))
        f = (s + 1) / w if s < w else min_lr + (1 - min_lr) * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, steps - w)))
        for o, b in zip(opts, base):
            for grp, l in zip(o.param_groups, b):
                grp["lr"] = l * f
        x, y = data.batch("train", bs, ctx, g)
        with autocast(dev.type):
            loss = loss_fn(model, x, y)
            total = loss + aux_weight * model.aux() if aux_weight else loss
        for o in opts:
            o.zero_grad(set_to_none=True)
        total.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        for o in opts:
            o.step()
        if on_step and s % 10 == 0:
            on_step(s, loss.item())
        if (s + 1) % eval_every == 0 or s == steps - 1:
            sync(dev.type)
            e0 = time.time()
            last = val_loss(model, data, bs, ctx)
            spent += time.time() - e0
            if on_eval:
                on_eval(s + 1, last, e0 - t0 - (spent - (time.time() - e0)))
    return last


@torch.no_grad()
def sample(model, idx, n, temperature=0.8, use_cache=False, gen=None):
    """temperature=0 is greedy."""
    model.eval()
    if use_cache:
        model.reset_cache()
    inp = idx
    for _ in range(n):
        logits = model(inp, use_cache=True) if use_cache else model(idx[:, -model.ctx:])
        logits = logits[:, -1].float()
        nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen)
        idx = torch.cat([idx, nxt], 1)
        inp = nxt
    return idx
