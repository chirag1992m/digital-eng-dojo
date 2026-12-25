import torch
from lab import arith as A
from lab.train import autocast


FLAWS = {
    "bonus": "0.5 bonus per step shown",
    "close": "within 10 counts as right",
}


def make_reward(kind):
    def bonus(tokens, nums):
        commas = (tokens[:, A.PROMPT_LEN:] == A.STOI[","]).sum(1).float().cpu()
        return A.correct(tokens, nums) + 0.5 * commas

    def close(tokens, nums):
        return torch.tensor([float(f is not None and abs(f - t) <= 10) for f, t in zip(A.finals(tokens), nums.sum(1).tolist())])

    return {"exact": A.correct, FLAWS["bonus"]: bonus, FLAWS["close"]: close}[kind]


def run(m, lab, flaw=FLAWS["bonus"], group=8, clip=0.2):
    dev, held = lab.device, A.problems(1000, 99)
    ref = A.base_model(lab).eval()
    before = A.accuracy(ref, held)
    lab.chart("acc", "Held-out accuracy, sampled at temperature 1", "GRPO step", "share correct")
    lab.chart("rew", "What the optimiser sees: mean reward", "GRPO step", "reward")
    lab.chart("len", "Length of the answer", "GRPO step", "generated tokens")
    lab.chart("kl", "Drift from the starting model", "GRPO step", "log-ratio per token (nats)")
    out = {}
    for j, kind in enumerate(("exact", flaw)):
        name = "exact answer" if kind == "exact" else flaw
        out[kind], model = grpo(m, lab, make_reward(kind), name, ref, held, before, group, clip, j / 2)
        show(lab, model, held, f"trained on: {name}")
    show(lab, ref, held, "before")
    lab.metric("Accuracy before", before)
    lab.metric("After, exact reward", out["exact"])
    lab.metric("After, flawed reward", out[flaw], note=flaw)
    lab.answer("after", 100 * out["exact"])
    lab.answer("hacked", 100 * out[flaw])
    lab.goal(out["exact"] >= 0.85, f"Held-out accuracy went from {before:.0%} to {out['exact']:.0%} with the exact reward, target 85%.")


def show(lab, model, held, title):
    nums, dev = held[:5], lab.device
    tok, _ = A.generate(model, A.prompts(nums).to(dev), A.sampler(1.0, torch.Generator(dev).manual_seed(1)))
    lab.text(f"Five held-out answers, {title}", "\n".join(f"{A.decode(t)}   {'right' if c else 'wrong'}" for t, c in zip(tok, A.correct(tok, nums))))


def grpo(m, lab, rf, name, ref, held, before, group, clip, frac):
    dev, model = lab.device, A.new_model().to(lab.device)
    model.load_state_dict(ref.state_dict())
    lab.point("acc", name, 0, before)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    steps, per, acc = lab.steps(80), 512 // group, before
    gen = torch.Generator(dev).manual_seed(0)
    model.eval()
    for s in range(steps):
        nums = A.problems(per, 10_000 + s).repeat_interleave(group, 0)
        tok, mask = A.generate(model, A.prompts(nums).to(dev), A.sampler(1.0, gen))
        r = rf(tok, nums).to(dev)
        adv, gm = m.group_advantages(r, group), mask[:, 1:]
        with torch.no_grad(), autocast(dev):
            old = m.token_logprobs(model(tok).float(), tok)
            kl = ((old - m.token_logprobs(ref(tok).float(), tok)) * gm).sum() / gm.sum()
        for _ in range(2):
            with autocast(dev):
                lp = m.token_logprobs(model(tok).float(), tok)
            loss = m.grpo_loss(lp, old, adv, gm, clip)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        lab.point("rew", name, s, r.mean().item())
        lab.point("len", name, s, mask.sum(1).mean().item())
        lab.point("kl", name, s, kl.item())
        if (s + 1) % 10 == 0 or s == steps - 1:
            acc = A.accuracy(model, held)
            lab.point("acc", name, s + 1, acc)
            lab.status(f"GRPO on: {name}, step {s + 1} of {steps}", frac + (s + 1) / steps / 2)
    return acc, model
