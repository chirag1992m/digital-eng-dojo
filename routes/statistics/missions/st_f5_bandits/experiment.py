import numpy as np
from stat_lab.real import load_bank


def run(m, lab, gap=0.08):
    gap = float(gap)
    probs = np.array([0.20, 0.32, 0.42, 0.48, 0.48 + gap], dtype=np.float64)
    T = 2000
    n_seeds = 40
    eps = 0.20
    c_ucb = 0.6  # tuned for Bernoulli rewards (sigma <= 0.5)

    lab.status(f"Running {n_seeds} seeds × {T} rounds (gap Δ = {gap})", 0.15)
    reg_eps = np.zeros(T, dtype=np.float64)
    reg_ucb = np.zeros(T, dtype=np.float64)
    reg_ts = np.zeros(T, dtype=np.float64)
    cnt_eps = np.zeros(len(probs), dtype=np.float64)
    cnt_ucb = np.zeros(len(probs), dtype=np.float64)
    cnt_ts = np.zeros(len(probs), dtype=np.float64)

    for s in range(n_seeds):
        r, c = m.run_eps_greedy(probs, T, eps=eps, seed=s)
        reg_eps += r
        cnt_eps += c
        r, c = m.run_ucb1(probs, T, c=c_ucb, seed=s)
        reg_ucb += r
        cnt_ucb += c
        r, c = m.run_thompson_beta(probs, T, seed=s)
        reg_ts += r
        cnt_ts += c

    reg_eps /= n_seeds
    reg_ucb /= n_seeds
    reg_ts /= n_seeds
    cnt_eps /= n_seeds
    cnt_ucb /= n_seeds
    cnt_ts /= n_seeds

    lab.status("Emitting regret curves and arm allocations", 0.85)
    lab.chart("regret", f"Mean cumulative regret over {n_seeds} seeds (Δ = {gap}, best p* = {probs[-1]:.2f})",
              "round t", "cumulative regret")
    for t in range(0, T, 25):
        lab.point("regret", f"ε-greedy (ε={eps})", t + 1, float(reg_eps[t]))
        lab.point("regret", f"UCB1 (c={c_ucb})", t + 1, float(reg_ucb[t]))
        lab.point("regret", "Thompson Sampling (Beta)", t + 1, float(reg_ts[t]))
    lab.point("regret", f"ε-greedy (ε={eps})", T, float(reg_eps[-1]))
    lab.point("regret", f"UCB1 (c={c_ucb})", T, float(reg_ucb[-1]))
    lab.point("regret", "Thompson Sampling (Beta)", T, float(reg_ts[-1]))

    lab.chart("arms", "Mean pulls allocated to each arm (out of 2,000 rounds)",
              "arm (true probability)", "mean pulls", kind="bar")
    for i, p in enumerate(probs):
        lbl = f"arm {i + 1} (p={p:.2f})"
        lab.bar("arms", lbl, float(cnt_eps[i]), f"ε-greedy (ε={eps})")
        lab.bar("arms", lbl, float(cnt_ucb[i]), f"UCB1 (c={c_ucb})")
        lab.bar("arms", lbl, float(cnt_ts[i]), "Thompson Sampling")

    final_eps = float(reg_eps[-1])
    final_ucb = float(reg_ucb[-1])
    final_ts = float(reg_ts[-1])

    lab.metric("ε-greedy final regret", final_eps, "regret", f"{100 * cnt_eps[-1] / T:.1f}% pulls on best arm")
    lab.metric("UCB1 final regret", final_ucb, "regret", f"{100 * cnt_ucb[-1] / T:.1f}% pulls on best arm")
    lab.metric("Thompson final regret", final_ts, "regret", f"{100 * cnt_ts[-1] / T:.1f}% pulls on best arm")
    lab.metric("Thompson vs ε-greedy savings", 100.0 * (1.0 - final_ts / final_eps), "%", "regret cut at T = 2000")

    _real_data(m, lab)
    lab.answer("eps_regret", final_eps)
    lab.answer("ts_regret", final_ts)
    lab.goal(
        final_ucb < final_eps and final_ts < final_ucb,
        f"Final regret at T=2000: Thompson {final_ts:.1f} < UCB1 {final_ucb:.1f} < ε-greedy {final_eps:.1f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    y, month = load_bank()
    rates = np.array([np.mean(y[month == k]) for k in (4, 6, 0, 7, 3, 9)])
    labels = ["May", "Jul", "Jan", "Aug", "Apr", "Oct"]
    T, seeds = 1500, 8
    lab.chart("real_bank", f"Real data: bandits simulated on a bank's true monthly conversion rates ({100 * rates.min():.0f}% to {100 * rates.max():.0f}% by month)", "call", "conversions lost to exploring")
    out, best = {}, int(np.argmax(rates))
    for name, fn in (("ε-greedy (0.1)", lambda s: m.run_eps_greedy(rates, T, eps=0.1, seed=s)), ("UCB1 (c = 0.5)", lambda s: m.run_ucb1(rates, T, c=0.5, seed=s)), ("Thompson sampling", lambda s: m.run_thompson_beta(rates, T, seed=s))):
        runs = [fn(s) for s in range(seeds)]
        curve = np.mean([r[0] for r in runs], axis=0)
        out[name] = (float(curve[-1]), 100.0 * float(np.mean([r[1][best] for r in runs])) / T)
        for t in list(range(0, T, 75)) + [T - 1]:
            lab.point("real_bank", name, t + 1, float(curve[t]))
    r, share = out["Thompson sampling"]
    lab.metric("Sales calls: conversions Thompson loses", r, f"in {T}", f"UCB1 {out['UCB1 (c = 0.5)'][0]:.0f}, ε-greedy {out['ε-greedy (0.1)'][0]:.0f}, random choice {T * (rates.max() - rates.mean()):.0f}; {share:.0f}% of calls went to the best arm ({labels[best]})")
