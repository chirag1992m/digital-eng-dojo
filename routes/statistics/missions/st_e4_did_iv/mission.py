META = dict(
    act=5, n=4, year=1994, title="Natural experiments: DiD & Instrumental Variables",
    tag="Difference-in-Differences & 2SLS IV",
    minutes=18, concepts=["did_iv"],
    models="Card & Krueger minimum wage, econometrics, geo-experiments & encouragement tests",
    brief="""
When an **unobserved** confounder $U$ affects both treatment and outcome, propensity weighting and covariate adjustment cannot remove the bias. Quasi-experimental designs exploit external variation instead: **Difference-in-Differences (DiD)** subtracts time-invariant group gaps under parallel trends, while **Two-Stage Least Squares (2SLS)** isolates exogenous variation from an instrument $Z$.

Implement three quasi-experimental estimators in pure NumPy:

1. `did_estimate(y_treat_pre, y_treat_post, y_ctrl_pre, y_ctrl_post)`: exact 2×2 DiD effect and independent-cell standard error `(est, se)`.
2. `parallel_trends_check(y_treat_series, y_ctrl_series, pre_len)`: OLS slope test on the pre-treatment difference `y_treat[:pre_len] - y_ctrl[:pre_len]`, returning `(slope, p_val)`.
3. `iv_2sls(y, d, z, X=None)`: Two-Stage Least Squares returning `(beta_iv, se_iv, first_stage_f)`, using **actual** `d` (not `d_hat`) for residuals and computing the exact partial first-stage F-statistic to diagnose weak instruments ($F < 10$).
""",
    refs=[],
    reads=[
        dict(t="Minimum Wages and Employment (Card & Krueger, 1994)",
             u="https://davidcard.berkeley.edu/papers/njmin-aer.pdf"),
        dict(t="Mostly Harmless Econometrics (Angrist & Pischke)",
             u="https://www.mostlyharmlesseconometrics.com/"),
        dict(t="Causal Inference for The Brave and True — DiD & IV chapters (Matheus Facure)",
             u="https://matheusfacure.github.io/python-causality-handbook/"),
    ],
    hints=[
        "For `did_estimate`, `est = (mean(tp1) - mean(tp0)) - (mean(cp1) - mean(cp0))`, and `se = sqrt(sum(var(cell, ddof=1) / len(cell)))` over all four cells.",
        "For `parallel_trends_check`, regress `diff = y_treat_series[:pre_len] - y_ctrl_series[:pre_len]` on `t = np.arange(pre_len)` with an intercept, then use `t_two_sided_p(slope / se_slope, pre_len - 2)` from `stat_lab.math_utils`.",
        "For `iv_2sls`, fit stage 1 `d ~ [1, X, z]` to get `d_hat` and partial F = `((rss0 - rss1) / q) / (rss1 / (n - p1))`. Fit stage 2 `y ~ [1, X, d_hat]`, then compute residuals with **actual** `d`: `resid = y - W_actual @ theta`, and `cov = s2 * inv(W_stage2.T @ W_stage2)`.",
    ],
    predict=[
        dict(id="ols_bias_est",
             q="True causal effect is `1.50`, but unobserved confounder `U` drives both treatment `D` and outcome `Y`. What biased slope does **naive OLS** estimate?",
             lo=0.0, hi=4.0, step=0.05, start=2.0, tol=0.45, unit="beta"),
        dict(id="first_stage_f",
             q="At the default instrument strength (`z_strength = 0.5`), what **first-stage F-statistic** does 2SLS report (Stock–Yogo threshold: `F > 10`)?",
             lo=0, hi=140, step=1, start=30, tol=20, unit="F"),
    ],
    knobs=[
        dict(id="z_strength", label="Instrument strength (first-stage compliance)",
             options=[0.15, 0.5, 1.0], default=0.5),
    ],
    goal="At default instrument strength, 2SLS has F > 10 and recovers the true effect (1.50) within ±0.45 while naive OLS errs by > 0.7; DiD recovers the +2.50 lift under parallel trends.",
    debrief="""
Both quasi-experiments recover causal effects despite unobserved confounders—**only when their identifying assumption holds**:

1. **2SLS and the weak-instrument trap.** With a strong randomized encouragement instrument (`z_strength = 0.5`, $F > 50$), 2SLS strips away unobserved confounding `U` and hits `1.50` while naive OLS sits way up near `2.4`. Switch the knob to `0.15` ($F < 10$): now the denominator of the Wald ratio approaches zero, 2SLS variance explodes, and finite-sample estimates drift straight back toward the biased OLS slope. Always report the first-stage $F$ and check Stock–Yogo's $F > 10$ rule.
2. **Never compute 2SLS SEs from stage-2 residuals.** Plugging `d_hat` into `y - W_stage2 @ theta` produces the wrong residual variance; you must evaluate residuals against actual `d`.
3. **DiD lives or dies by parallel trends.** When pre-treatment trajectories move in parallel (`p > 0.05`), 2×2 DiD cleanly isolates the `+2.50` policy lift. When the treated group was already climbing faster pre-policy (`parallel_trends_check` flags `p < 0.01`), DiD attributes the pre-existing momentum to the policy and massively overstates the lift.

**On real data.** John Snow used this design in 1855. Between two cholera epidemics, one London water company moved its intake to cleaner water. In the 16 districts it partly served, deaths fell from about 219 to 134; in 12 comparison districts they rose slightly, a relative change of **−43%**. The estimator here treats districts as fresh samples each year and gives t = **−1.2**. Comparing each district with itself gives t = **−3.5**, because big districts stay big. With one earlier epidemic, the parallel-trends assumption cannot be tested. (The IV charts stay simulated.)
""",
)
