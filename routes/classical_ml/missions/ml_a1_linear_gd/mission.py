META = dict(
    act=1, n=1, year=1964, title="Normal equations vs gradient descent", tag="OLS, conditioning & Nesterov momentum",
    minutes=15, concepts=["linear_gd"], models="",
    brief="""
Least squares has an exact closed-form optimum, yet real ML pipelines almost always optimize it iteratively with gradient descent. When features sit on wildly different scales, the loss surface stretches into a narrow canyon and vanilla gradient descent zig-zags painfully slowly along the valley floor.

Implement three core linear-optimization primitives in pure NumPy:

1. `ols_svd(X, y)` — exact least squares with intercept `(w, b)` solved via SVD on centered data, avoiding the conditioning-squaring hazard of explicitly forming $X^T X$.
2. `condition_number(X)` — ratio of the largest to smallest nonzero singular value of centered $X$ (the Hessian condition number scales as $\\kappa(X_c)^2$).
3. `gd_linear(X, y, lr, steps, momentum=0.0, nesterov=False)` — gradient descent minimizing $\\frac{1}{2n}\\|Xw + b - y\\|_2^2$ with optional **Polyak heavy-ball** or **Nesterov lookahead** momentum, returning `(w, b, loss_history)`.
""",
    refs=[],
    reads=[
        dict(t="Google ML Crash Course — Linear Regression & Gradient Descent", u="https://developers.google.com/machine-learning/crash-course/linear-regression"),
        dict(t="Gabriel Goh (Distill) — Why Momentum Really Works", u="https://distill.pub/2017/momentum/"),
        dict(t="Hastie, Tibshirani & Friedman — The Elements of Statistical Learning, Ch. 3", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`ols_svd`: center `Xc = X - X.mean(axis=0)` and `yc = y - y.mean()`, take thin SVD `u, s, vt = np.linalg.svd(Xc, full_matrices=False)`, invert singular values above `1e-12 * max(Xc.shape) * s[0]`, set `w = vt.T @ (s_inv * (u.T @ yc))`, and recover `b = y_mean - x_mean @ w`.",
        "`condition_number`: center `Xc = X - X.mean(axis=0)`, compute `s = np.linalg.svd(Xc, compute_uv=False)`, keep entries `> 1e-12 * s[0]`, and return `float(nonzero[0] / nonzero[-1])`.",
        "`gd_linear`: maintain velocities `vw, vb` initialized to zero. For Nesterov (`nesterov=True`), evaluate the residual at the lookahead point `(w + momentum * vw, b + momentum * vb)`; otherwise at `(w, b)`. Update `vw = momentum * vw - lr * gw`, `w += vw` (and similarly for `b`), then record `0.5 * mean((X @ w + b - y) ** 2)`.",
    ],
    predict=[
        dict(
            id="gd_gap",
            q="On the unscaled 4-feature regression problem (`scale_ratio = 10`, Hessian condition number `200`, initial MSE gap ~55), how much **MSE gap** above the exact OLS optimum remains after **150 steps** of **vanilla GD**?",
            lo=0.0, hi=10.0, step=0.1, start=0.2, tol=0.8, unit="",
        ),
        dict(
            id="std_steps",
            q="After **standardizing** the exact same features to zero mean and unit variance, how many steps does **vanilla GD** need to push the MSE gap below `0.01`?",
            lo=1.0, hi=150.0, step=1.0, start=60.0, tol=10.0, unit="steps",
        ),
    ],
    knobs=[dict(id="scale_ratio", label="Feature scale ratio", options=[1.0, 10.0, 25.0], default=10.0)],
    goal="At scale_ratio = 10, Polyak and Nesterov momentum cut the 150-step MSE gap > 100× below vanilla GD, and feature standardization reaches MSE gap < 0.01 in under 20 steps.",
    debrief="""
When one feature spans `10×` the scale of another (plus mild `0.5` correlation between the two small-scale features), the centered feature condition number is **$\\kappa(X_c) = \\sqrt{200} \\approx 14.1$**, and the MSE Hessian $H = \\frac{1}{n} X_c^T X_c$ squares that to **$\\kappa(H) = 200$**.

To keep gradient descent from exploding along the steepest direction ($\\lambda_{\\max} = 100$), the learning rate is forced down to $\\eta \\approx 0.9 / 100 = 0.009$. Along the shallowest valley direction ($\\lambda_{\\min} = 0.5$), each vanilla GD step moves by only $0.45\\%$ of the remaining error — so after **150 steps**, an MSE gap of **~1.30** still sits unresolved.

**Momentum (`β = 0.9`)** accumulates velocity along the consistent shallow slope while damping oscillations across the steep walls, collapsing the 150-step gap by **> 10,000×** down to `~2e-6`. **Nesterov lookahead** evaluates the gradient *after* taking the momentum jump, braking earlier on high-curvature directions and converging even more cleanly than Polyak heavy-ball.

Best of all: **standardizing features** reduces $\\kappa(H)$ from `200` to `3`, letting even plain vanilla GD hit `< 0.01` MSE gap in roughly **9 steps**. Always precondition the geometry before tuning the optimizer.

**On real data.** Eleven lab measurements of 1,599 real red wines have a condition number of about **45,000** in raw units, because sulfur dioxide is counted in tens and density varies in the third decimal. After 1,000 steps, raw-unit gradient descent has closed only about 60% of the gap to the OLS optimum. Standardizing drops the condition number to **7.2**, and the same method is essentially done in 32 steps.""",
)
