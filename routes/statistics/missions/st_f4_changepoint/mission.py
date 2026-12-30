META = dict(
    act=6, n=4, year=2007, title="Detect the regime shift online",
    tag="CUSUM & Bayesian Online Changepoint",
    minutes=20, concepts=["changepoint"],
    models="site reliability alerting, industrial quality control, finance regime detection, and A/B guardrail monitors",
    brief="""
Metrics break quietly. Latency creeps up by 1.5σ, a model silently drifts, or a payment funnel shifts overnight. Thresholding individual points fails: tight limits flood you with false alarms, while wide limits miss moderate shifts forever.

Two classic online algorithms solve this by accumulating evidence sequentially:
1. **Page's two-sided CUSUM (1954):** tracks cumulative upward and downward excursions above a slack `k` (typically half the target shift):
   `S_pos[t] = max(0, S_pos[t−1] + (x[t] − μ₀) − k)`
   `S_neg[t] = max(0, S_neg[t−1] + (μ₀ − x[t]) − k)`
   and triggers an alarm whenever `S_pos[t] > h` or `S_neg[t] > h`.
2. **Bayesian Online Changepoint Detection — BOCPD (Adams & MacKay, 2007):** maintains the exact posterior distribution `P(r_t | x_{0:t})` over the **run length** `r_t` (how many observations since the last changepoint) using a Normal–Inverse-Gamma conjugate prior and exact Student-t predictive probabilities. Unlike CUSUM, BOCPD needs no known baseline mean `μ₀` and adapts to *both* mean and variance shifts!

Implement `cusum_detect(x, mu0, k, h)` and `bocpd(x, hazard, mu0, kappa0, alpha0, beta0)` in pure NumPy.
""",
    refs=[],
    reads=[
        dict(t="Page (1954) — Continuous Inspection Schemes (Biometrika)", u="https://doi.org/10.1093/biomet/41.1-2.100"),
        dict(t="Adams & MacKay (2007) — Bayesian Online Changepoint Detection", u="https://arxiv.org/abs/0710.3742"),
        dict(t="Gregory Gundersen — Bayesian Online Changepoint Detection", u="https://gregorygundersen.com/blog/2019/08/13/bocd/"),
    ],
    hints=[
        "In `cusum_detect(x, mu0, k, h)`, loop over `x`, update `s_pos = max(0.0, s_pos + (val - mu0) - k)` and `s_neg = max(0.0, s_neg + (mu0 - val) - k)`, record `S_pos[t], S_neg[t]`, and append `t` to `alarms` if `s_pos > h or s_neg > h`.",
        "For the Normal–Inverse-Gamma predictive log-PDF of `xt` given `(mu, kappa, alpha, beta)`: it is Student-t with `df = 2 * alpha`, location `mu`, and `scale2 = beta * (kappa + 1) / (alpha * kappa)`. Use `stat_lab.math_utils.log_gamma` and `logsumexp`.",
        "At each step `t >= 1` in `bocpd`, compute `log_cp = log(hazard) + log_pred_prior(x[t])` for `r_t = 0`, and `log_grow = log(1 - hazard) + log(R) + log_pred_runs(x[t])` for `r_t = 1..t`. Normalize with `logsumexp`, then prepend the prior to `(mu, kappa, alpha, beta)` and apply the conjugate NIG update with `x[t]`.",
    ],
    predict=[
        dict(id="cusum_delay", q="When a `+1.5σ` mean shift hits at `t = 120`, how many steps on average does CUSUM (`k = 0.75, h = 4.5`) take to raise its first alarm?", lo=1, hi=40, step=0.5, start=12.0, tol=5.0, unit="steps"),
        dict(id="bocpd_rl_135", q="On the test stream with a `+1.5σ` shift at `t = 120`, BOCPD's expected run length climbs to ~115 right before the shift. What is its **expected run length at `t = 135`** (15 steps after the shift)?", lo=0, hi=135, step=1, start=45, tol=22, unit="steps"),
    ],
    knobs=[dict(id="shift_sigma", label="Mean shift size (σ)", options=[0.8, 1.5, 2.5], default=1.5)],
    goal="CUSUM detects the regime shift with mean delay < 20 steps at < 15% pre-shift false-alarm rate, and BOCPD's expected run length collapses below 35 by t = 135.",
    debrief="""
**1. The CUSUM tradeoff frontier.** Lowering threshold `h` detects shifts faster, but false alarms before `t = 120` explode exponentially. Raising `h` pushes false alarms toward zero while detection delay grows only linearly as `≈ h / (δ − k)`. Setting slack `k = δ / 2` minimizes detection delay for a shift of size `δ` (Lorden's optimality).

**2. BOCPD detects *multiple* shifts without knowing the new mean.** Notice what happens at `t = 240` when the metric shifts a second time: CUSUM's `S_pos` was saturated from the first shift and relies on knowing `μ₀ = 0`, whereas BOCPD cleanly resets its posterior run length *twice*—dropping near 0 after `t = 120`, rebuilding linearly through the new regime, and collapsing again right after `t = 240`.

**3. Small shifts take a few observations to overcome the hazard prior.** Try `shift_sigma = 0.8`: a single `0.8σ` point looks completely normal, so neither algorithm fires at `t = 120`, yet after ~15–20 consistent samples both accumulate overwhelming evidence of a regime change.

**On real data.** The flow of the Nile dropped around 1899, from an average of **1,098** to **850**. Monitoring it year by year against the first 20 years, CUSUM raises its alarm in **1902**, three to four years later. By 1910, Bayesian detection dates the change to **1899**. Climate and dam building near Aswan around that time are both proposed causes; a detector tells you *when*, not *why*.
""",
)
