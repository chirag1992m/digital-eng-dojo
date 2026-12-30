META = dict(
    act=5, n=2, year=1972, title="Beyond Gaussian noise: IRLS for GLMs",
    tag="Logistic & Poisson IRLS, deviance",
    minutes=18, concepts=["glm_irls"],
    models="R glm(), statsmodels GLM, insurance & click-rate models",
    brief="""
Counts cannot be negative and probabilities cannot exceed 1, yet naive OLS treats every outcome as Gaussian with constant variance. Nelder and Wedderburn (1972) unified exponential-family regression into **Generalized Linear Models**, fit in a handful of Newton steps via **Iteratively Reweighted Least Squares (IRLS)**.

Implement three GLM primitives in pure NumPy:

1. `irls_logistic(X, y, max_iter=25, tol=1e-8)`: logit link $\\mu = \\sigma(X\\beta)$, weights $w_i = \\mu_i(1-\\mu_i)$, working response $z = \\eta + (y - \\mu)/w$, returning `(beta, se, deviance)`.
2. `irls_poisson(X, y, max_iter=25, tol=1e-8)`: log link $\\mu = \\exp(X\\beta)$, weights $w_i = \\mu_i$, working response $z = \\eta + (y - \\mu)/\\mu$, returning `(beta, se, deviance)`.
3. `dispersion_estimate(y, mu, p)`: Pearson $\\chi^2$ dispersion $\\hat\\phi = \\frac{1}{n-p}\\sum_i \\frac{(y_i - \\mu_i)^2}{\\mu_i}$ to diagnose overdispersed count data.
""",
    refs=[],
    reads=[
        dict(t="Generalized Linear Models (Nelder & Wedderburn, 1972)",
             u="https://www.jstor.org/stable/2344614"),
        dict(t="Generalized Linear Models, 2nd ed. (McCullagh & Nelder)",
             u="https://www.routledge.com/Generalized-Linear-Models/McCullagh-Nelder/p/book/9780412317606"),
        dict(t="Foundations of Linear and Generalized Linear Models (Agresti)",
             u="https://www.wiley.com/en-us/Foundations+of+Linear+and+Generalized+Linear+Models-p-9781118730058"),
    ],
    hints=[
        "At each IRLS step, solve the weighted normal equations `(X.T @ (w[:, None] * X)) beta = X.T @ (w * z)` using `np.linalg.solve`.",
        "For Poisson, initialize `beta` with `np.linalg.lstsq(X, np.log(y + 0.5), rcond=None)[0]` (or clip `eta = X @ beta` to `[-20, 20]`) so `np.exp(eta)` never overflows on step 1.",
        "Poisson deviance is `2 * sum(y * log(y / mu) - (y - mu))` with `0 * log(0) = 0`. Standard errors come from `np.sqrt(np.diag(np.linalg.inv(X.T @ (w[:, None] * X))))`.",
    ],
    predict=[
        dict(id="irls_iters",
             q="How many IRLS Newton iterations does logistic regression need to reach within `1e-6` of the optimal deviance (while gradient descent needs 100+)?",
             lo=1, hi=25, step=1, start=10, tol=5, unit="iters"),
        dict(id="dispersion",
             q="On Negative-Binomial count data with overdispersion `alpha = 0.5` (default knob), what Pearson dispersion `phi` do you expect (pure Poisson = 1.0)?",
             lo=0.5, hi=8.0, step=0.1, start=1.8, tol=1.2, unit="phi"),
    ],
    knobs=[
        dict(id="overdisp", label="Negative-Binomial overdispersion (alpha)",
             options=[0.0, 0.5, 1.5], default=0.5),
    ],
    goal="Poisson IRLS recovers the log-rate slope within ±0.15 with zero negative predictions, and quasi-Poisson SE restores overdispersed coverage to >= 90%.",
    debrief="""
Three practical lessons come straight out of the experiment:

1. **Link functions respect domain geometry.** OLS draws a straight line right through zero and predicts negative counts at low $x$, while under-predicting the exponential rise at high $x$. Poisson IRLS operates linearly on $\\log\\mu$ and maps smoothly back through $\\exp(\\eta) > 0$.
2. **IRLS is Newton-Raphson in disguise.** Because canonical-link GLMs have strictly convex negative log-likelihoods, IRLS uses the exact Fisher information curvature at every iteration—achieving quadratic convergence in ~5–7 iterations where first-order gradient descent crawls for over a hundred steps.
3. **Check dispersion on every count model.** A Poisson GLM assumes $\\operatorname{Var}(Y\\mid x) = \\mu$. Real event counts almost always exhibit extra-Poisson heterogeneity ($\\operatorname{Var} = \\mu + \\alpha\\mu^2$), yielding Pearson dispersion $\\hat\\phi > 1$. Naive Poisson SEs shrink by $\\sqrt{\\hat\\phi}$ and destroy CI coverage; inflating SEs by $\\sqrt{\\hat\\phi}$ (quasi-Poisson) or switching to Negative Binomial immediately fixes inference.

**On real data.** Real hourly bike rentals have a dispersion of **39**, where Poisson assumes 1, even after accounting for hour, weather, year and working day. Standard errors must grow by **6.3×**. For heart failure, one standard deviation more ejection fraction goes with an odds ratio of **0.44** for death (95% CI 0.31 to 0.61). That is an association, not the effect of a treatment.
""",
)
