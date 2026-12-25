"""A verifiable task for the reasoning missions: add four two-digit numbers, writing the running totals.

    37+48+15+92=85,100,192.          '.' ends the answer

The base model is trained on worked examples in which some running totals contain a slip, the way scraped
solutions do, and some of which write the total again as a check. So it knows the method, but is unreliable: a small stand-in for an SFT model before RL.
"""
import torch
import torch.nn.functional as F
from .gpt import GPT
from .harness import WORK
from .train import autocast

CHARS = "0123456789+=,._"
STOI = {c: i for i, c in enumerate(CHARS)}
EOS, PAD = STOI["."], STOI["_"]
PROMPT_LEN, MAX_NEW, CTX = 12, 28, 40


def decode(ids):
    return "".join(CHARS[int(i)] for i in ids).replace("_", "")


def problems(n, seed):
    """(n, 4) numbers. There are 81 million different problems, so a new seed is unseen data."""
    return torch.randint(10, 100, (n, 4), generator=torch.Generator().manual_seed(seed))


def prompts(nums):
    return torch.tensor([[STOI[c] for c in "+".join(map(str, r)) + "="] for r in nums.tolist()])


def worked(nums, slip, gen):
    """Prompt plus running totals. With probability `slip` a step is off by 1 or 10, and the error carries on."""
    again = torch.rand(len(nums), 3, generator=gen) < 0.15  # 0-3 repeats of the last total, "to check"
    rows, hit = [], torch.rand(len(nums), 3, generator=gen) < slip
    delta = torch.tensor([-10, -1, 1, 10])[torch.randint(4, (len(nums), 3), generator=gen)]
    for r, h, d, a in zip(nums.tolist(), hit.tolist(), delta.tolist(), again.long().cumprod(1).sum(1).tolist()):
        tot, out = r[0], []
        for i, x in enumerate(r[1:]):
            tot += x + (d[i] if h[i] else 0)
            out.append(str(tot))
        out += out[-1:] * a
        s = "+".join(map(str, r)) + "=" + ",".join(out) + "."
        rows.append([STOI[c] for c in s.ljust(PROMPT_LEN + MAX_NEW, "_")])
    return torch.tensor(rows)


@torch.no_grad()
def generate(model, prompt, pick, max_new=MAX_NEW):
    """prompt (b, 12). `pick(logits (b, V)) -> (b, 1)`. Returns tokens (b, 12 + max_new) and a 0/1 mask of the
    generated tokens, end token included, padding excluded."""
    was = model.training
    model.eval()
    ids, done = prompt, torch.zeros(len(prompt), dtype=torch.bool, device=prompt.device)
    mask = [torch.zeros_like(prompt, dtype=torch.float)]
    for _ in range(max_new):
        with autocast(prompt.device.type):
            logits = model(ids)[:, -1].float()
        logits[:, PAD] = -torch.inf
        t = pick(logits).squeeze(1)
        t = torch.where(done, PAD, t)
        mask.append((~done).float()[:, None])
        done = done | (t == EOS)
        ids = torch.cat([ids, t[:, None]], 1)
    model.train(was)
    return ids, torch.cat(mask, 1)


def sampler(temperature=1.0, gen=None):
    if temperature == 0:
        return lambda l: l.argmax(-1, keepdim=True)
    return lambda l: torch.multinomial(torch.softmax(l / temperature, -1), 1, generator=gen)


def finals(tokens):
    """The number after the last comma of each row, or None if the answer did not end properly."""
    out = []
    for r in tokens[:, PROMPT_LEN:].tolist():
        s = "".join(CHARS[i] for i in r)
        a, dot, _ = s.partition(".")
        a = a.rsplit(",", 1)[-1]
        out.append(int(a) if dot and a.isdigit() and len(a) < 6 else None)
    return out


def correct(tokens, nums):
    return torch.tensor([float(f == t) for f, t in zip(finals(tokens), nums.sum(1).tolist())])


def accuracy(model, nums, temperature=1.0, seed=0):
    dev = next(model.parameters()).device
    g = torch.Generator(dev).manual_seed(seed)
    ids, _ = generate(model, prompts(nums).to(dev), sampler(temperature, g))
    return correct(ids, nums).mean().item()


def new_model(dim=192, layers=4):
    return GPT(len(CHARS), dim, layers, 6, CTX)


def base_model(lab, slip=0.25, steps=2500, quiet=False):
    """Trained once, then read from workspace/cache."""
    steps = lab.steps(steps)
    f = WORK / "cache" / f"arith-{slip}-{steps}.pt"
    model = new_model().to(lab.device)
    if f.exists():
        model.load_state_dict(torch.load(f, map_location=lab.device, weights_only=True))
        return model
    if not quiet:
        lab.status("First use: training the base model on worked examples (cached afterwards)")
    gen = torch.Generator().manual_seed(0)
    pool = worked(problems(60_000, 1), slip, gen).to(lab.device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05, betas=(0.9, 0.95))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
    for s in range(steps):
        w = pool[torch.randint(len(pool), (256,), device=lab.device)]
        x, y = w[:, :-1], w[:, 1:].clone()
        y[:, :PROMPT_LEN - 1] = -100
        y[y == PAD] = -100
        with autocast(lab.device):
            loss = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), f)
    return model
