"""A run came back wrong. Nothing crashed. The code below was used, unchanged. There is more than one bug."""
import math
import torch
import torch.nn.functional as F


def lr_at(step, total_steps, peak_lr, warmup_steps):
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return peak_lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))


def loss_on(model, x, y):
    return F.cross_entropy(model(x).float().flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    return sum(loss_on(model, x, y).item() for x, y in batches) / len(batches)


def accumulate(model, micro_batches):
    """Fills .grad with the mean gradient across micro_batches (matching one combined batch).
    Returns the scalar mean loss across micro_batches (unscaled by 1/K).
    """
    model.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in micro_batches:
        loss = loss_on(model, x, y)
        loss.backward()
        total += loss.item()
    return total / len(micro_batches)


def fit(model, next_batch, val_batches, updates, accum=4, peak_lr=3e-3, eval_every=50, log=lambda **kw: None):
    """`updates` optimizer updates, each from `accum` micro-batches."""
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)
    warmup = max(1, updates // 20)
    step = 0
    model.train()
    for update in range(updates):
        micro_batches = []
        for _ in range(accum):
            for group in opt.param_groups:
                group["lr"] = lr_at(step, updates, peak_lr, warmup)
            micro_batches.append(next_batch())
            step += 1
        loss = accumulate(model, micro_batches)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = evaluate(model, val_batches) if (update + 1) % eval_every == 0 else None
        log(update=update, train=loss, grad_norm=float(norm), val=val)
    return model
