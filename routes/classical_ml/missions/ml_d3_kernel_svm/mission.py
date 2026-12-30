META = dict(
    act=4, n=3, year=1998, title="Bend space with the kernel trick", tag="Gram matrix, RBF/Poly kernels & Dual SVM",
    minutes=15, concepts=["kernel_svm"], models="",
    brief="""
No straight line can separate two concentric rings in 2D — yet mapping $(x_1, x_2) \\mapsto (x_1, x_2, x_1^2 + x_2^2)$ makes them trivially separable by a flat plane. The **kernel trick** computes inner products $K_{ij} = \\langle \\phi(x_i), \\phi(x_j) \\rangle$ in high- or infinite-dimensional spaces **without ever materializing $\\phi(x)$**.

Implement the dual kernel machinery in pure NumPy:

1. `kernel_matrix(X1, X2, kernel="rbf", gamma=1.0, degree=3, coef0=1.0)` — Gram matrix supporting `"linear"`, `"poly"` ($(\\gamma x_1^\\top x_2 + c_0)^d$), and `"rbf"` ($\\exp(-\\gamma \\|x_1 - x_2\\|^2)$ via `pairwise_sq_dists`).
2. `kernel_ridge_fit_predict(X_tr, y_tr, X_te, lam=1e-2, **kernel_kw)` — exact dual Kernel Ridge Regression $K_{\\text{te}}(K_{\\text{tr}} + \\lambda I)^{-1} y_{\\text{tr}}$.
3. `dual_svm_fit(X, y_pm1, C=1.0, kernel="rbf", gamma=1.0, degree=3, coef0=1.0, max_iter=300)` and `dual_svm_predict(...)` — simplified SMO / dual coordinate ascent enforcing $0 \\le \\alpha_i \\le C$ and $\\sum_i \\alpha_i y_i = 0$, returning `(alpha, b, sv_idx)`.
""",
    refs=[],
    reads=[
        dict(t="Schölkopf & Smola — Learning with Kernels", u="https://mitpress.mit.edu/9780262536578/learning-with-kernels/"),
        dict(t="Platt (1998) — Sequential Minimal Optimization (SMO)", u="https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/"),
        dict(t="Bishop — Pattern Recognition and Machine Learning (Ch. 6–7)", u="https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
        dict(t="Kernel Method Overview (Wikipedia)", u="https://en.wikipedia.org/wiki/Kernel_method"),
    ],
    hints=[
        "`kernel_matrix`: use `X1 @ X2.T` for linear, `(gamma * (X1 @ X2.T) + coef0) ** degree` for poly, and `np.exp(-gamma * pairwise_sq_dists(X1, X2))` for RBF.",
        "`kernel_ridge_fit_predict`: solve `(K_tr + lam * np.eye(n)) @ alpha = y_tr` with `np.linalg.solve`, then return `K_te @ alpha`.",
        "`dual_svm_fit`: maintain `f_vals = K @ (alpha * y)` incrementally in O(n) per pair update `(i, j)`. Compute exact box bounds `[lo, hi]` from `y[i]*y[j]`, step `aj_new = clip(aj_old - y[j]*(E_i - E_j)/eta, lo, hi)` where `eta = 2*K[i,j] - K[i,i] - K[j,j]`, update `ai_new = ai_old + y[i]*y[j]*(aj_old - aj_new)`, and update bias `b` from the free support vectors.",
    ],
    predict=[
        dict(id="lin_acc", q="On 2D concentric circles (outer radius 1.0, inner radius 0.45), what test accuracy does a **linear SVM** achieve?", lo=35.0, hi=100.0, step=1.0, start=85.0, tol=15.0, unit="%"),
        dict(id="rbf_acc", q="Switch to an **RBF Dual SVM** (`gamma = 1.5`, `C = 2.0`) on the exact same concentric circles without engineering any manual radius feature. What test accuracy does it achieve?", lo=50.0, hi=100.0, step=1.0, start=75.0, tol=10.0, unit="%"),
    ],
    knobs=[dict(id="gamma", label="RBF bandwidth gamma", options=[0.1, 1.5, 25.0], default=1.5)],
    goal="Linear SVM stays below 65% on concentric circles, while both RBF Dual SVM and RBF Kernel Ridge (gamma=1.5) exceed 95% test accuracy.",
    debrief="""
Every linear classifier on concentric circles is geometrically trapped not far above chance (**~62%** here): any straight line cuts the outer ring and inner ring symmetrically. Replacing the dot product $x_i^\\top x_j$ with $K(x_i, x_j) = \\exp(-\\gamma \\|x_i - x_j\\|^2)$ (or a degree-2 polynomial kernel) implicitly lifts the points into a space where radial distance is linear — jumping test accuracy to **100%** with zero manual feature engineering!

Sweeping `gamma` reveals the **kernel bandwidth trade-off**: tiny `gamma = 0.05` makes the kernel overly flat (98% of points become support vectors and accuracy sags), moderate `gamma ≈ 1.5` carves a smooth circular decision boundary with few support vectors, and huge `gamma = 50` shrinks every Gaussian bump into a needle around each training point — driving the support-vector share from **16%** back up to **~62%**. Test accuracy still reads 100% because these rings are dense and well separated, so the support-vector count is your early warning: on sparser or noisier data the same setting memorizes.

**On real data.** Real digits show the damage that the clean rings hide. At `gamma = 0.2` the RBF SVM scores **97.5%** against **93.4%** for a linear one. At `gamma = 3` every training image becomes a support vector and accuracy falls to **87%**, *below* the linear model.""",
)
