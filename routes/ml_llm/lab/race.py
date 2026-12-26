"""Rules of the final race: what is measured, and how. Read it, it is short."""
import time
import torch
from .train import autocast, lm_loss, sync, val_loss

CTX = 128                 # characters per window, for training and scoring
MAX_PARAMS = 2_000_000    # total, not active
MAX_CACHE = 1024          # bytes per token at 128 tokens, counted at 2 bytes per value
SECONDS = 40              # training time on the wall clock; evaluation is not counted


def _tensors(model):
    """Plain tensor attributes of all modules. Parameters and buffers live elsewhere, so this finds caches."""
    return {(n, k): v.numel() for n, m in model.named_modules() for k, v in vars(m).items() if isinstance(v, torch.Tensor)}


@torch.no_grad()
def cache_bytes(model, vocab):
    """Bytes per token that the model keeps after reading a full window."""
    dev, was = next(model.parameters()).device, model.training
    model.eval()
    model.reset_cache()
    before = _tensors(model)
    model(torch.randint(vocab, (1, CTX), device=dev), use_cache=True)
    after = _tensors(model)
    model.reset_cache()
    model.train(was)
    return 2 * sum(max(0, n - before.get(k, 0)) for k, n in after.items()) / CTX


@torch.no_grad()
def cache_error(model, vocab):
    """Largest difference in logits between one full pass and prefill plus single steps."""
    dev = next(model.parameters()).device
    model.eval()
    x = torch.randint(vocab, (2, 24), device=dev)
    full = model(x)
    model.reset_cache()
    out = [model(x[:, :10], use_cache=True)] + [model(x[:, t:t + 1], use_cache=True) for t in range(10, 24)]
    model.reset_cache()
    return (torch.cat(out, 1) - full).abs().max().item()


@torch.no_grad()
def future_leak(model, vocab):
    """Change in earlier logits when only the last token changes. Must be zero."""
    dev = next(model.parameters()).device
    model.eval()
    x = torch.randint(vocab, (2, 24), device=dev)
    y = x.clone()
    y[:, -1] = (y[:, -1] + 1) % vocab
    return (model(x) - model(y))[:, :-1].abs().max().item()


def drive(model, data, opts, lr_scale, batch=64, seconds=SECONDS, aux_weight=0.0, clip=1.0, on_eval=None, seed=0):
    """Train until the clock runs out. lr_scale gets the elapsed share of the time, 0 to 1. Returns loss, steps."""
    dev = data.train.device
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    gen = torch.Generator().manual_seed(seed)
    model.train()
    spent, step, marks = 0.0, 0, [seconds * f for f in (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9)]
    sync(dev.type)
    t0 = time.time()
    while spent < seconds:
        scale = lr_scale(spent / seconds)
        for o, b in zip(opts, base):
            for g, lr in zip(o.param_groups, b):
                g["lr"] = lr * scale
        with autocast(dev.type):
            loss = lm_loss(model, *data.batch("train", batch, CTX, gen))
            total = loss + aux_weight * model.aux() if aux_weight else loss
        for o in opts:
            o.zero_grad(set_to_none=True)
        total.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        for o in opts:
            o.step()
        step += 1
        if step % 4 == 0:
            sync(dev.type)  # the clock must see finished work, not queued work
        spent = time.time() - t0
        if marks and spent >= marks[0]:
            marks.pop(0)
            sync(dev.type)
            e0 = time.time()
            if on_eval:
                on_eval(spent, val_loss(model, data, 64, CTX, 8))
            t0 += time.time() - e0
    sync(dev.type)
    final = val_loss(model, data, 64, CTX, 40)
    if on_eval:
        on_eval(seconds, final)
    return final, step
