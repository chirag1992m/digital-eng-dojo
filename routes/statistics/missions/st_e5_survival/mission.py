META = dict(
    act=5, n=5, year=1958, title="Right-censored clocks: Kaplan-Meier & Cox",
    tag="Kaplan-Meier, log-rank & Cox PH",
    minutes=18, concepts=["survival"],
    models="lifelines, R survival, clinical trials & SaaS retention analytics",
    brief="""
In clinical trials and user retention cohorts, the study ends before every clock stops. Some subjects are **right-censored**: you know they survived past time $t$, not when they will eventually fail. Dropping censored observations throws away your longest survivors and produces massive downward bias.

Implement the three foundational survival-analysis estimators in pure NumPy:

1. `kaplan_meier(times, events)`: product-limit survival curve $S(t_k) = \\prod_{j \\le k} (1 - d_j / n_j)$ at sorted unique event times plus Greenwood standard errors `(event_times, surv, se)`.
2. `log_rank_test(times, events, group)`: Mantel–Cox two-sample $\\chi^2$ test comparing `group == 1` vs `group == 0`, returning `(chi2, p_val)` via `stat_lab.math_utils.chi2_sf`.
3. `cox_ph_fit(times, events, X, max_iter=30, tol=1e-7)`: Breslow partial log-likelihood Newton–Raphson estimator returning `(beta, hazard_ratios)` where `hazard_ratios = exp(beta)`.
""",
    refs=[],
    reads=[
        dict(t="Nonparametric Estimation from Incomplete Observations (Kaplan & Meier, 1958)",
             u="https://www.jstor.org/stable/2281868"),
        dict(t="Regression Models and Life-Tables (Cox, 1972)",
             u="https://www.jstor.org/stable/2985181"),
        dict(t="Computer Age Statistical Inference — Ch. 9 Survival Analysis (Efron & Hastie)",
             u="https://hastie.su.domains/CASI/"),
    ],
    hints=[
        "In `kaplan_meier`, a subject censored at time `t_k` is still in the risk set `n_k = sum(times >= t_k)` when `d_k` events occur at `t_k`. Greenwood's variance accumulates `d_k / (n_k * (n_k - d_k))` and gives `se_k = S_k * sqrt(gw_sum)`.",
        "In `log_rank_test`, at each unique event time `t_k`, the hypergeometric expectation for group 1 is `e1_k = d_k * (n1_k / n_k)` and variance is `n1_k * (n_k - n1_k) * d_k * (n_k - d_k) / (n_k^2 * (n_k - 1))`.",
        "In `cox_ph_fit`, at each event time `t_k` with `d_k` events and risk weights `w = exp(X[risk] @ beta)`, the score adds `sum(X[ev]) - d_k * x_bar` and the Fisher information adds `d_k` times the weighted covariance of `X[risk]`.",
    ],
    predict=[
        dict(id="naive_median",
             q="For the treatment arm (true median ≈ 15.8), what biased median duration do you get if you **drop censored rows** (`median(times[events == 1])`)?",
             lo=2.0, hi=20.0, step=0.5, start=12.0, tol=3.5, unit="time"),
        dict(id="cox_hr",
             q="With true hazard ratio `0.55` (default knob), what **Cox PH hazard ratio** `exp(beta)` does partial likelihood estimate on this cohort?",
             lo=0.2, hi=1.2, step=0.02, start=0.70, tol=0.18, unit="HR"),
    ],
    knobs=[
        dict(id="hazard_ratio", label="True treatment hazard ratio",
             options=[0.4, 0.55, 0.85], default=0.55),
    ],
    goal="Cox PH recovers the true hazard ratio within ±0.18, and Kaplan-Meier beats the naive uncensored median by at least 2× lower error.",
    debrief="""
Right-censoring is informative of survival length even when censoring itself is completely random: subjects who live longest are the ones most likely to reach the end of follow-up without failing.

1. **Why naive averages collapse.** Throwing away censored rows deletes the right tail of the survival distribution. On the treated arm (true median `15.8`), dropping censored users shrinks the reported median down to roughly half the truth—and the bias grows worse the shorter your observation window.
2. **Kaplan–Meier keeps every person in the denominator while they are at risk.** Each censored observation contributes survival evidence right up to the moment they leave follow-up, then exits the risk set cleanly without counting as a failure.
3. **Cox PH skips the baseline hazard altogether.** By conditioning on who is still at risk at each observed failure time, Cox's partial likelihood cancels out the unknown baseline hazard $h_0(t)$ and estimates the multiplicative hazard ratio $\\exp(\\beta)$ directly—even with ~50% censoring.

**On real data.** Among 299 real heart-failure patients, about **40%** of those with an ejection fraction of 30% or lower were still alive at 200 days, against **74%** of the rest (log-rank p = **3e-8**). Two thirds of all patients were alive when last contacted, so dropping them would be absurd. In the Cox model, a standard deviation more creatinine goes with a hazard ratio of **1.43**. These are prognostic associations, not effects of treatment.
""",
)
