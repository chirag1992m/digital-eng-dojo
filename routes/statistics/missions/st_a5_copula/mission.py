META = dict(
    act=1, n=5, year=1959, title="Correlation misses the crash", tag="Pearson, Spearman, Kendall & tail dependence",
    minutes=15, concepts=["copula"], models="",
    brief="""
Linear correlation (`Pearson r`) is only a complete summary of dependence for **jointly Gaussian** variables. In finance, reliability engineering, and heavy-tailed telemetry, two portfolios can have the **exact same marginals** and the **exact same Pearson correlation `r = 0.60`**, yet one suffers **twice as many simultaneous crashes** because of its **copula**.

Implement four dependence measures in pure NumPy:

1. `pearson_r(x, y)` — linear sample correlation coefficient.
2. `spearman_rho(x, y)` — Pearson correlation on average ranks (`stat_lab.math_utils.rankdata`).
3. `kendall_tau(x, y)` — rank concordance $\\tau_b = (C - D) / \\sqrt{(C + D + T_x)(C + D + T_y)}$ handling ties cleanly.
4. `upper_tail_dependence(x, y, q=0.95)` — empirical conditional tail probability $P(\\hat{F}_Y(Y) > q \\mid \\hat{F}_X(X) > q)$ using pseudo-observations $\\hat{F}(x) = \\text{rank}(x) / (n + 1)$.
""",
    refs=[],
    reads=[
        dict(t="Embrechts, McNeil & Straumann — Correlation and Dependence in Risk Management", u="https://people.math.ethz.ch/~embrecht/ftp/pitfalls.pdf"),
        dict(t="Anscombe (1973) — Graphs in Statistical Analysis", u="https://www.jstor.org/stable/2682899"),
        dict(t="Wikipedia — Copula (probability theory) & Sklar's Theorem", u="https://en.wikipedia.org/wiki/Copula_(probability_theory)"),
    ],
    hints=[
        "`pearson_r`: center `dx = x - mean(x)`, `dy = y - mean(y)`, divide `sum(dx * dy)` by `sqrt(sum(dx^2) * sum(dy^2))`.",
        "`spearman_rho`: simply call `pearson_r(rankdata(x), rankdata(y))` using `rankdata` from `stat_lab.math_utils`.",
        "`kendall_tau`: for every pair `i < j`, compare signs of `dx = x[j] - x[i]` and `dy = y[j] - y[i]`: `dx * dy > 0` is concordant (`C`), `< 0` discordant (`D`), `dx == 0 & dy != 0` is an x-tie (`Tx`), `dy == 0 & dx != 0` is a y-tie (`Ty`). `upper_tail_dependence`: let `u = rankdata(x) / (n + 1)`, `v = rankdata(y) / (n + 1)`, return `mean(v[u > q] > q)`.",
    ],
    predict=[
        dict(id="t_tail_99", q="A Gaussian copula and a **Student-t(df=3)** copula are matched to the **exact same `N(0, 1)` marginals** and **exact same Pearson `r = 0.60`**. At the 99th percentile (`q = 0.99`), the Gaussian copula's joint-extreme probability `P(U > 0.99 | V > 0.99)` is ~19%. What is it for the **Student-t(df=3) copula**?", lo=0.0, hi=80.0, step=1.0, start=22.0, tol=8.0, unit="%"),
        dict(id="outlier_pearson", q="Take 200 pairs with strong linear correlation `r = 0.85` (both `N(0, 1)`), then corrupt **just 1 single point** to `(+12, −12)`. Spearman stays above `0.80`. What does **Pearson `r`** drop to?", lo=-0.5, hi=1.0, step=0.02, start=0.65, tol=0.15, unit=""),
    ],
    knobs=[dict(id="df", label="Student-t copula degrees of freedom", options=[2, 3, 10], default=3)],
    goal="Student-t copula exhibits higher extreme tail dependence than Pearson-matched Gaussian at q=0.99, Spearman recovers 1.0 on exp(3x), and rank correlation resists the single outlier where Pearson collapses.",
    debrief="""
**Sklar's theorem** splits any multivariate distribution into two independent ingredients: its **marginals** and its **copula** (the dependence structure on uniform ranks).

A **Gaussian copula** has zero asymptotic tail dependence ($\\lambda_U = 0$ for any $|\\rho| < 1$): the further you push into the tail (`q = 0.95 → 0.99 → 0.995`), the more extreme events decouple. A **Student-t copula** shares a common random volatility factor $1/\\sqrt{W/\\nu}$, giving positive tail dependence even with identical `N(0, 1)` marginals and identical Pearson `r = 0.60`. At `q = 0.99` and `df = 3`, joint extreme shocks happen **roughly twice as often** (~39% vs ~19%) — the exact blind spot implicated in pre-2008 Gaussian-copula credit models.

Meanwhile, **Spearman $\\rho$** and **Kendall $\\tau_b$** operate on ranks: they are invariant to any strictly increasing transform like `y = exp(3x)` (where Pearson drops sharply) and barely flinch when **1 outlier in 200** crashes Pearson `r` from `0.85` down near `0.07`.

**On real data.** Two pairs of real wine measurements show that correlation does not tell you about extremes. Sugar and density have Pearson **0.89**, and the most sugary 5% of wines are also among the densest 5% in **86%** of cases. Free and total sulfur dioxide correlate at a healthy **0.65**, yet their extremes coincide only **20%** of the time. For tumour radius and area, which are linked by a curve, Spearman is **0.9996** while Pearson stops at **0.987**.
""",
)
