META = dict(
    act=3, n=4, year=2017, title="Stop peeking at your p-values",
    tag="Peeking, O'Brien-Fleming & mSPRT",
    minutes=18, concepts=["sequential"],
    models="Optimizely Stats Engine, Eppo, Statsig, Spotify Confidence, and FDA clinical trials",
    brief="""
A fixed-horizon `p < 0.05` test guarantees a 5% false-positive rate **only if you look once**, at the pre-committed sample size. Check the dashboard after every batch of users and stop as soon as `p < 0.05`, and a pure A/A test with zero real lift will cross the line roughly **25% of the time** within 20 looks.

Two principled sequential designs let you monitor continuously without inflating false positives:

1. **Group-sequential boundaries (`obrien_fleming_boundary`)** — spend almost no α early via Lan-DeMets O'Brien-Fleming alpha spending (`alpha_cum(t) = 2 * norm_sf(z_{1-alpha/2} / sqrt(t))`), reserving nearly all your budget for later looks.
2. **Always-valid p-values (`msprt_pvalue`)** — Johari et al.'s mixture Sequential Probability Ratio Test integrates the normal likelihood ratio over a zero-mean prior `N(0, tau2)` on the effect size. By Ville's martingale inequality, `p_n = min(1, 1 / max_{t <= n} Lambda_t)` stays valid under *arbitrary* continuous peeking.

Implement `fixed_horizon_z`, `obrien_fleming_boundary`, and `msprt_pvalue` in pure NumPy, then race them across 400 A/A null experiments and 200 real-lift runs.
""",
    refs=[],
    reads=[
        dict(t="Evan Miller: How Not To Run an A/B Test", u="https://www.evanmiller.org/how-not-to-run-an-ab-test.html"),
        dict(t="Johari et al. (2017): Peeking at A/B Tests — Why It Matters, and What to Do About It (KDD)", u="https://dl.acm.org/doi/10.1145/3097983.3097992"),
        dict(t="Kohavi, Tang & Xu: Trustworthy Online Controlled Experiments (Ch. 17)", u="https://experimentguide.com/"),
    ],
    hints=[
        "In `fixed_horizon_z(diff, se)`, compute `z = diff / se` and two-sided `p = 2 * norm_sf(abs(z))`.",
        "In `obrien_fleming_boundary`, compute `spent[k] = 2 * norm_sf(z_alpha / sqrt(t_k))` at `t_k = k / num_looks`, take incremental spending `d_k = spent[k] - spent[k-1]`, and invert safely via `-norm_ppf(d_k / 2)` (avoiding `1 - tiny == 1.0` precision loss!).",
        "In `msprt_pvalue`, work in log-space to avoid overflow: `log_lam = 0.5 * log(sigma2 / (sigma2 + n*tau2)) + tau2 * sum_diff**2 / (2 * sigma2 * (sigma2 + n*tau2))`, then take `exp(-np.maximum.accumulate(np.maximum(0.0, log_lam)))`.",
    ],
    predict=[
        dict(
            id="peeking_fpr",
            q="Across 400 A/A tests (zero true lift) checked at `20` evenly spaced looks with raw `p < 0.05`, what percentage falsely declare a winner?",
            lo=5, hi=60, step=1, start=12, tol=8, unit="%",
        ),
        dict(
            id="msprt_fpr",
            q="Across the exact same 400 A/A tests and 20 looks, what percentage falsely declare a winner under always-valid **mSPRT** (`p ≤ 0.05`)?",
            lo=0, hi=20, step=0.5, start=5, tol=4, unit="%",
        ),
    ],
    knobs=[
        dict(id="looks", label="Number of interim looks", options=[5, 10, 20], default=20),
    ],
    goal="Naive peeking inflates A/A false positives well above 5%, while both O'Brien-Fleming and always-valid mSPRT stay at or below 5% and still catch real lifts.",
    debrief="""
**A random walk eventually visits every boundary if you watch it long enough.**

Under a null A/A test, the cumulative z-score behaves like a rescaled Brownian motion. Peeking 20 times with fixed-horizon `p < 0.05` gives the walk 20 chances to briefly wander past `±1.96`, inflating the cumulative false-positive rate from `5%` to roughly **25%**—five times higher than advertised.

Both sequential defenses keep the A/A false-positive rate strictly at or below `5%`, with different trade-offs:

- **O'Brien-Fleming (alpha spending)** requires fixing a maximum horizon `N` (and spends almost zero α on early looks, demanding extreme z-scores early while staying closer to a fixed test near the end).
- **mSPRT** needs *no* pre-committed number of looks or maximum sample size at all: because the mixture likelihood ratio `Lambda_n` is a nonnegative martingale with expectation `1` under `H_0`, Ville's inequality guarantees `P(sup_n Lambda_n >= 1/α) <= α` forever—even if you inspect the test after every single user!

**On real data.** The peeking problem appears with real outcomes too. We split 45,211 real bank sales calls into random arms, so there was no effect to find, and looked 14 times. Stopping at the first p < 0.05 declares a winner in **21%** of 400 replays. O'Brien-Fleming boundaries give **2.5%** and the always-valid p-value **1.5%**, both safely under 5%.
""",
)
