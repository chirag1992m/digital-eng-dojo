META = dict(
    act=2, n=1, year=1992, title="Decompose the error", tag="Bias-variance & double descent",
    minutes=20, concepts=["bias_variance"], models="",
    brief="""
Every regression prediction error splits cleanly into three pieces: **squared bias** (systematic underfitting), **variance** (sensitivity to which training sample you got), and **irreducible noise** $\\sigma^2$.

Classical statistics stops at the U-shaped tradeoff: as model complexity grows toward the interpolation threshold $p = n$, variance explodes. Yet modern overparameterized models ($p \\gg n$) exhibit **double descent**—past $p = n$, the **minimum-$L_2$-norm** interpolator smooths out again and test error drops a *second* time.

Implement three building blocks in pure NumPy:

1. `bias_variance_decompose(preds_matrix, y_true_noiseless, noise_var=0.0)` — verify the exact identity $\\mathbb{E}[(y - \\hat{f}(x))^2] = \\text{Bias}^2 + \\text{Var} + \\sigma^2$ across trials.
2. `min_norm_ridge(X_tr, y_tr, X_te, lam=1e-8)` — SVD ridge / minimum-norm solver that works seamlessly in underparameterized ($p < n$), exact-interpolation ($p = n$), and overparameterized ($p > n$) regimes.
3. `random_relu_features(X, W, b)` — elementwise $\\max(0, XW + b)$ random feature map so you can sweep width $p$ right across $p = n$ and watch double descent unfold.
""",
    refs=[],
    reads=[
        dict(t="MLU-Explain — The Bias-Variance Tradeoff", u="https://mlu-explain.github.io/bias-variance/"),
        dict(t="MLU-Explain — Double Descent", u="https://mlu-explain.github.io/double-descent/"),
        dict(t="Belkin et al. (2019) — Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-Off", u="https://www.pnas.org/doi/10.1073/pnas.1903070116"),
        dict(t="Hastie, Tibshirani & Friedman — The Elements of Statistical Learning, Ch. 7.3", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`bias_variance_decompose`: take `mean_pred = np.mean(preds, axis=0)`. Then `bias2 = mean((mean_pred - y_true)**2)`, `variance = mean(np.var(preds, axis=0, ddof=0))`, and `total_mse = bias2 + variance + noise_var`.",
        "`min_norm_ridge`: run thin SVD `U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)`. For `lam > 0`, compute `factors = s / (s * s + lam)` (for `lam <= 0`, invert only singular values above `1e-12 * s[0]`), form `w = Vt.T @ (factors * (U.T @ y_tr))`, and return `X_te @ w`.",
        "`random_relu_features`: return `np.maximum(0.0, X @ W + b)` as a float64 NumPy array.",
    ],
    predict=[
        dict(id="best_deg", q="On noisy `sin(2πx)` (`n = 24` training points, noise `σ = 0.35`), which polynomial degree (`1..11`) minimizes total test MSE?", lo=1, hi=11, step=1, start=7, tol=1, unit="deg"),
        dict(id="peak_p", q="Sweeping random ReLU width `p` from `4` to `160` on `n = 40` training points with tiny ridge `λ = 1e-6`, at what width `p` does test MSE hit its **peak**?", lo=4, hi=160, step=4, start=160, tol=12, unit="features"),
    ],
    knobs=[dict(id="lam", label="Ridge regularization λ", options=[1e-6, 1e-2, 1.0], default=1e-6)],
    goal="Exact bias² + variance + σ² decomposition holds, polynomial degree ~3 wins the classical U-curve, and at λ = 1e-6 random ReLU test MSE peaks near p = n = 40 before descending >5x by p = 160.",
    debrief="""
**1. Exact error decomposition.** Averaging predictions across repeated training sets isolates systematic error (`Bias²`, how far the average fit misses the true function) from sampling instability (`Variance`, how wildly individual fits jump around). Using population variance (`ddof=0`), `Bias² + Variance + σ²` equals expected noisy test MSE to machine precision. On noisy `sin(2πx)`, degree 1–2 underfits badly (`Bias² ≈ 0.15`), degree **3** hits the classical sweet spot, and degree 8–11 explodes in variance from Runge oscillations.

**2. Why double descent spikes at `p = n`.** Through the SVD lens, `w = V diag(s / (s² + λ)) Uᵀ y`. Right at the interpolation threshold `p = n = 40`, the random feature matrix is nearly square and its smallest singular value `s_min` approaches zero. With tiny `λ = 1e-6`, dividing by `s_min` amplifies observation noise catastrophically.

**3. Why `p >> n` descends again—and how `λ` erases the peak.** Once `p` grows far past `n`, the smallest nonzero singular value grows back up (`∝ √p − √n`), and the minimum-$L_2$-norm solution spreads weights gently across all `p` features instead of straining a single fragile direction. Try raising the **λ knob** to `1.0`: ridge regularization damps tiny singular values cleanly, turning the scary double-descent spike into a smooth, monotone descent!

**On real data.** Double descent also appears on real handwritten digits with 100 training images. Median test MSE falls to **0.46** at `p = 50`, spikes to **~4.3** just past `p = n`, then drops to **0.28** at `p = 800`. With `λ = 1` the spike disappears. The bias and variance curves need simulated data, because they compare against a noise-free truth nobody has for real data.""",
)
