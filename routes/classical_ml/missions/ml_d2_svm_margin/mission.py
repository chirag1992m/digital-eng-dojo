META = dict(
    act=4, n=2, year=1995, title="Maximize the margin: Linear SVM", tag="Hinge loss, Pegasos & support vectors",
    minutes=15, concepts=["svm_margin"], models="",
    brief="""
Infinitely many lines can separate two clusters. A Support Vector Machine picks the **widest street** — maximizing geometric margin $1 / \\|w\\|$ while paying linear hinge slack $C \\cdot \\frac{1}{n} \\sum_i \\max(0, 1 - y_i(x_i^\\top w + b))$ only for points inside or across the margin.

Implement the primal Linear SVM engine in pure NumPy:

1. `hinge_loss_and_grad(X, y_pm1, w, b, C=1.0)` — exact objective $\\frac{1}{2}\\|w\\|^2 + C \\cdot \\text{mean}(\\max(0, 1 - y(Xw + b)))$ and its subgradients `(loss, grad_w, grad_b)`.
2. `fit_linear_svm(X, y_pm1, C=1.0, steps=800, lr=0.1, seed=0)` — primal subgradient / Pegasos-style solver (with ball projection $\\|w\\| \\le \\sqrt{2C}$) returning `(w, b, loss_hist)`.
3. `geometric_margin(w)` — half-street width $1 / \\|w\\|$.
4. `find_support_vectors(X, y_pm1, w, b, tol=1e-2)` — indices of training points on or violating the margin: $y_i(x_i^\\top w + b) \\le 1 + \\text{tol}$.
""",
    refs=[],
    reads=[
        dict(t="Cortes & Vapnik (1995) — Support-Vector Networks", u="https://link.springer.com/article/10.1007/BF00994018"),
        dict(t="Shalev-Shwartz et al. (2011) — Pegasos: Primal Estimated sub-GrAdient SOlver for SVM", u="https://home.ttic.edu/~nati/Publications/PegasosMPB.pdf"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 12 (SVMs)", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="Bishop — Pattern Recognition and Machine Learning (Ch. 7)", u="https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
    ],
    hints=[
        "`hinge_loss_and_grad`: compute `margins = y * (X @ w + b)`. Points with `margins < 1.0` are active; `grad_w = w - (C / n) * (X.T @ (active * y))` and `grad_b = -(C / n) * sum(active * y)`.",
        "`fit_linear_svm`: scale the diminishing step size for large `C` (e.g. `eta = (lr / sqrt(max(1, C / 4))) / (1 + 0.01 * t)`), project `w` onto `||w|| <= sqrt(2 * C)` (since `0.5 ||w*||^2 <= J(0, 0) = C`), and keep the lowest-loss iterate (or tail average).",
        "`geometric_margin`: `1.0 / max(np.linalg.norm(w), 1e-12)`. `find_support_vectors`: `np.where(y * (X @ w + b) <= 1.0 + tol)[0]`.",
    ],
    predict=[
        dict(id="sv_pct_20", q="On overlapping 2D Gaussians, raising `C` from `0.1` (almost every point is a support vector) to `20.0` shrinks the margin. Roughly what % of training points remain **support vectors** at `C = 20.0`?", lo=0.0, hi=100.0, step=1.0, start=55.0, tol=15.0, unit="%"),
        dict(id="ols_out_acc", q="Add 20 easy far-away `+1` points at `x = +16` to a clean `±1.5` binary dataset (Linear SVM ignores them and stays near 100%). What does **Least-Squares (OLS)** test accuracy drop to?", lo=40.0, hi=100.0, step=1.0, start=85.0, tol=15.0, unit="%"),
    ],
    knobs=[dict(id="C", label="Slack penalty C", options=[0.1, 1.0, 20.0], default=1.0)],
    goal="Margin shrinks monotonically from C=0.1 to C=20.0, support-vector fraction drops by > 30 pp, and Linear SVM beats OLS by > 30 pp under far-away easy outliers.",
    debrief="""
Sweeping `C` exposes the **soft-margin trade-off** directly: small `C = 0.1` heavily penalizes `||w||^2`, carving a wide street (`1 / ||w|| > 5`) that puts almost every training example inside the margin (`100%` support vectors). Raising `C = 20` prioritizes margin violations over width, tightening the street (`1 / ||w|| < 1`) until only the **~18%** closest boundary points control the hyperplane.

The outlier experiment highlights why **hinge loss** dominates **squared loss** for classification. Twenty easy `+1` examples far away at `x = +16` have `y(xw + b) >> 1`, giving **zero hinge loss and zero subgradient** — the SVM boundary barely flinches (**~100%** accuracy). Least-squares penalizes predicting `+12` instead of `+1`, dragging the entire threshold past the `+1` cluster and collapsing test accuracy to **~50%**.

**On real data.** On real breast cancer data, raising `C` from 0.1 to 20 cuts the support vectors from **81%** of tumours to **14%** and lifts test accuracy from **88.5%** to **97.4%**.""",
)
