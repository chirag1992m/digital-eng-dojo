META = dict(
    act=1, n=2, year=1996, title="Ridge, Lasso, and Elastic Net", tag="L2 closed form & L1 coordinate descent",
    minutes=15, concepts=["regularization"], models="",
    brief="""
When you have dozens of correlated features and only a handful carry real signal, ordinary least squares overfits every noise column. Adding a penalty shrinks variance — and the **geometry** of the penalty determines whether noise features merely shrink or vanish to exact zero.

Implement three regularization engines in pure NumPy:

1. `ridge_fit(X, y, lam)` — exact closed-form Ridge regression penalizing the slope weights `w` **only** (never the intercept `b`), solving $(X_c^T X_c + \\lambda I) w = X_c^T y_c$ on centered data and recovering $b = \\bar{y} - \\bar{x}^T w$.
2. `soft_threshold(rho, lam)` — the proximal L1 operator $S(\\rho, \\lambda) = \\operatorname{sign}(\\rho)\\max(|\\rho| - \\lambda, 0)$.
3. `elastic_net_cd(X, y, lam, l1_ratio=1.0, max_iter=300, tol=1e-7)` — cyclic coordinate descent on centered data minimizing $\\frac{1}{2n}\\|y - Xw - b\\|_2^2 + \\lambda \\alpha \\|w\\|_1 + \\frac{1}{2}\\lambda (1 - \\alpha)\\|w\\|_2^2$, where `l1_ratio=1.0` gives exact Lasso and `l1_ratio=0.0` matches Ridge at penalty `n * lam`.
""",
    refs=[],
    reads=[
        dict(t="Tibshirani (1996) — Regression Shrinkage and Selection via the Lasso (JRSS-B)", u="https://www.jstor.org/stable/2346178"),
        dict(t="Friedman, Hastie & Tibshirani (2010) — Regularization Paths via Coordinate Descent (glmnet)", u="https://www.jstatsoft.org/article/view/v033i01"),
        dict(t="Google ML Crash Course — Overfitting & Regularization", u="https://developers.google.com/machine-learning/crash-course/overfitting/regularization"),
        dict(t="Hastie, Tibshirani & Friedman — The Elements of Statistical Learning, Ch. 3.4", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`ridge_fit`: compute `x_mean = X.mean(axis=0)`, `y_mean = y.mean()`, center `Xc = X - x_mean` and `yc = y - y_mean`, solve `(Xc.T @ Xc + lam * np.eye(d)) w = Xc.T @ yc`, and return `(w, y_mean - x_mean @ w)`.",
        "`soft_threshold`: `np.sign(rho) * np.maximum(np.abs(rho) - lam, 0.0)`, returning a Python `float` for scalar inputs and an array otherwise.",
        "`elastic_net_cd`: precompute `z[j] = mean(Xc[:, j] ** 2)` and maintain residual `r = yc - Xc @ w`. For each coordinate `j`, compute `rho_j = dot(Xc[:, j], r) / n + z[j] * w[j]`, set `w_new = soft_threshold(rho_j, lam * l1_ratio) / (z[j] + lam * (1 - l1_ratio))`, and update `r -= Xc[:, j] * (w_new - w[j])`.",
    ],
    predict=[
        dict(
            id="zeros",
            q="On a correlated 30-feature problem (`n = 120`, 5 true nonzero weights, 25 pure noise features), how many of the **25 noise features** does **Lasso** (`l1_ratio = 1.0`, `λ = 0.30`) shrink to **exact zero**?",
            lo=0.0, hi=25.0, step=1.0, start=6.0, tol=5.0, unit="features",
        ),
        dict(
            id="lasso_mse",
            q="OLS gets ~4.4 test MSE on this 30-feature problem (irreducible noise floor is 4.0). What test MSE does **Lasso** (`l1_ratio = 1.0`) achieve at `λ = 0.30`?",
            lo=3.5, hi=8.0, step=0.1, start=5.8, tol=0.6, unit="",
        ),
    ],
    knobs=[dict(id="l1_ratio", label="Elastic Net L1 ratio (α)", options=[0.0, 0.5, 1.0], default=1.0)],
    goal="At λ = 0.30 on the 30-feature sparse correlated problem, Lasso beats OLS test MSE and zeros out at least 15 of the 25 noise features, while Ridge zeros out 0.",
    debrief="""
With `n = 120` samples and `d = 30` correlated features (`0.65^|i-j|` Toeplitz covariance), **OLS** wastes 25 degrees of freedom fitting pure noise, pushing test MSE up from the irreducible floor `4.0` to **~4.4**.

**Ridge** (`l1_ratio = 0.0`) smoothly shrinks every coefficient via an L2 sphere constraint. That lowers variance, but at `λ = 0.30` it also shrinks the five *true* weights hard, and the added bias pushes test MSE up to **~6.2**, worse than OLS. Its smooth boundary never snaps a coefficient to exact zero either (**0 / 25** noise features eliminated). The MSE-vs-λ chart shows how much gentler Ridge's λ has to be.

**Lasso** (`l1_ratio = 1.0`) places sharp corners along every coordinate axis. Inside cyclic coordinate descent, the soft-thresholding dead zone `[-λ, +λ]` kills every noise coordinate whose partial correlation falls below `λ`, zeroing out **~22 of the 25 noise features** at `λ = 0.30` and cutting the *excess* test MSE above the noise floor roughly in half (**~4.2** vs 4.4).

Switch the `l1_ratio` knob to **0.5 (Elastic Net)**: mixing L1 and L2 still zeroes ~16 noise features while encouraging strongly correlated true features (`w_0, w_1`) to share weight rather than arbitrarily dropping one.

**On real data.** On 1,599 real red wines with 77 quadratic features and only 150 training rows, OLS is a disaster (test MSE **2.32**, far worse than predicting the mean). The best Lasso gets **0.44** using **15** of the 77 features, and Ridge, at a suitable λ, gets **0.45**. The other charts use simulated data so that the true zero weights are known.""",
)
