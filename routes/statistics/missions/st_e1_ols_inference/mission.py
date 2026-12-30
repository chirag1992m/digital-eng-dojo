META = dict(
    act=5, n=1, year=1980, title="Coefficients, leverage, and sandwich errors",
    tag="OLS, Cook's D, VIF & HC3 sandwich",
    minutes=18, concepts=["ols_sandwich"],
    models="R lm & sandwich, statsmodels, Stata vce(robust)",
    brief="""
Ordinary least squares coefficients are unbiased even when residual variance changes across $x$, yet **classical standard errors assume homoskedasticity**. When error variance grows in the tails of $x$, classical confidence intervals shrink far below their nominal 95% coverage and hand out false discoveries.

Implement four workhorse regression diagnostics in pure NumPy:

1. `ols_fit(X, y)`: QR-based least squares returning `(beta, residuals, leverage)`, where `leverage` is the diagonal $h_{ii}$ of the hat matrix $H = Q Q^T$.
2. `hc3_se(X, residuals, leverage)`: both classical homoskedastic SEs and MacKinnon–White **HC3 sandwich** SEs using $(X^T X)^{-1} X^T \\operatorname{diag}\\!\\left(\\frac{e_i^2}{(1 - h_{ii})^2}\\right) X (X^T X)^{-1}$.
3. `cooks_distance(residuals, leverage, p)`: Cook's $D_i = \\frac{e_i^2}{p s^2} \\frac{h_{ii}}{(1 - h_{ii})^2}$, combining residual size and leverage.
4. `vif(X)`: Variance Inflation Factor $1 / (1 - R_j^2)$ for each non-intercept predictor column.
""",
    refs=[],
    reads=[
        dict(t="A Heteroskedasticity-Consistent Covariance Matrix Estimator (White, 1980)",
             u="https://www.jstor.org/stable/1912934"),
        dict(t="All of Statistics — Ch. 13 Linear and Logistic Regression (Wasserman)",
             u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Regression and Other Stories (Gelman, Hill & Vehtari)",
             u="https://avehtari.github.io/ROS-Examples/"),
    ],
    hints=[
        "With reduced QR `Q, R = np.linalg.qr(X, mode='reduced')`, `beta = np.linalg.solve(R, Q.T @ y)` and the hat diagonal is simply `np.sum(Q ** 2, axis=1)`.",
        "For HC3, build the diagonal weights `w = (residuals / (1.0 - leverage)) ** 2`, then form `meat = (X * w[:, None]).T @ X` and `cov_hc3 = xtx_inv @ meat @ xtx_inv`.",
        "For `vif(X)`, regress column `j` on an intercept plus all other columns of `X`, compute `r2 = 1 - ss_res / ss_tot`, and return `1 / (1 - r2)`.",
    ],
    predict=[
        dict(id="classical_cov",
             q="With heteroskedasticity `Var(ε | x) = 0.05 + |x|^2` (default knob), what empirical coverage does a nominal 95% **classical OLS** confidence interval achieve?",
             lo=40, hi=100, step=1, start=90, tol=10, unit="%"),
        dict(id="hc3_cov",
             q="On the exact same Monte Carlo trials, what empirical coverage does the **HC3 sandwich** 95% confidence interval achieve?",
             lo=40, hi=100, step=1, start=90, tol=8, unit="%"),
    ],
    knobs=[
        dict(id="hetero_power", label="Heteroskedasticity exponent (Var ~ |x|^p)",
             options=[0.0, 2.0, 4.0], default=2.0),
    ],
    goal="Under default heteroskedasticity, HC3 95% CI coverage holds inside 91%–98% while classical OLS under-covers by at least 12 percentage points.",
    debrief="""
When residual variance grows with $|x|$, observations far from the mean carry the **most leverage** on the slope and simultaneously the **largest noise**. Classical OLS averages the residual variance across all rows, completely missing that the high-leverage tails are noisier than average.

The **HC3 sandwich** estimator replaces the single pooled $\\hat\\sigma^2$ with row-specific squared residuals inflated by $(1 - h_{ii})^{-2}$. That small-sample leverage correction accounts for the fact that high-leverage points pull the regression line toward themselves and artificially shrink their own raw residuals.

Try switching the knob to `0.0`: under true homoskedasticity, classical and HC3 coverage match at ~95% with negligible efficiency loss—which is why White/HC3 robust errors are the default in modern applied econometrics. At `4.0`, classical coverage collapses below 65%, while HC3 still protects inference.

Finally, watch the single high-leverage outlier: its raw residual is modest because it yanked the fitted line toward itself, yet **Cook's distance** multiplies residual size by $h_{ii}/(1 - h_{ii})^2$ and immediately flags it far above the $4/n$ rule of thumb.

**On real data.** In a regression on 4,898 real white wines, density has a VIF of **27**, since it is nearly determined by sugar and alcohol. One wine with 66 g/L of sugar has a Cook's distance of **1.17**, all by itself. That is also why the robust HC3 error for density is **3.3×** the classical one. Look at that row before trusting either number.
""",
)
