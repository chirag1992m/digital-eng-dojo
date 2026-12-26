import torch
from lab import arith as A


def run(m, lab, top_p=1.0, problems=300):
    dev, model = lab.device, A.base_model(lab).eval()
    held, NMAX = A.problems(problems, 77), 32
    truth = held.sum(1).tolist()
    ns, temps = [1, 2, 4, 8, 16, 32], [0.3, 0.7, 1.0, 1.4, 2.0]
    lab.chart("vote", "Self-consistency: accuracy of the majority answer", "samples per problem", "share correct", logx=True)
    lab.chart("single", "One sample against a vote of 32", "temperature", "share correct")
    lab.chart("agree", "Is agreement a confidence score? (temperature 1, 32 samples)", "share of samples that agree with the majority", "accuracy of the vote", kind="bar")
    prompts = A.prompts(held).to(dev)
    acc = {}
    for i, t in enumerate(temps):
        g = torch.Generator(dev).manual_seed(0)
        pick = lambda l: torch.multinomial(m.top_p_filter(m.scale_logits(l, t), top_p), 1, generator=g)
        cols = []
        for k in range(0, NMAX, 8):
            tok, _ = A.generate(model, prompts.repeat_interleave(8, 0), pick)
            f = A.finals(tok)
            cols.append([f[r * 8:(r + 1) * 8] for r in range(problems)])
            lab.status(f"Sampling at temperature {t}", (i + k / NMAX) / len(temps))
        votes = [sum((c[r] for c in cols), []) for r in range(problems)]
        # one sample: average over all 32 columns, less noisy than the first column
        for n in ns:
            hits = [sum(m.majority_vote(v[j:j + n]) == y for j in range(0, NMAX, n)) / (NMAX // n) for v, y in zip(votes, truth)]
            acc[t, n] = sum(hits) / problems
            lab.point("vote", f"T = {t}", n, acc[t, n])
        lab.point("single", "one sample", t, acc[t, 1])
        lab.point("single", "vote of 32", t, acc[t, NMAX])
        if t == 1.0:
            rows = []
            for v, y in zip(votes, truth):
                w = m.majority_vote(v)
                rows.append((sum(a == w for a in v) / NMAX, w == y))
            for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, 1.01)):
                b = [ok for a, ok in rows if lo <= a < hi]
                if b:
                    lab.bar("agree", f"{lo:.0%}-{min(hi, 1):.0%} (n={len(b)})", sum(b) / len(b))
    greedy = A.accuracy(model, held, 0)
    lab.metric("Greedy, one pass", greedy)
    lab.metric("Temperature 1, one sample", acc[1.0, 1])
    lab.metric("Temperature 1, vote of 32", acc[1.0, 32])
    best = max((acc[t, 32], t) for t in temps)
    lab.metric("Temperature 2, vote of 32", acc[2.0, 32])
    lab.answer("v8", 100 * acc[1.0, 8])
    lab.answer("hot", 100 * acc[2.0, 32])
    lab.goal(acc[1.0, 32] - acc[1.0, 1] > 0.3, f"A vote of 32 adds {100 * (acc[1.0, 32] - acc[1.0, 1]):.0f} points to one sample at temperature 1, target 30. Best temperature for the vote: {best[1]}.")
