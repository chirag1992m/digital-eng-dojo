META = dict(
    act=1, n=3, year=1958, title="Probabilities from log-odds", tag="Binary logistic & multiclass softmax",
    minutes=15, concepts=["logistic"], models="",
    brief="""
Linear regression outputs unbounded numbers; classification needs calibrated probabilities. Logistic regression maps a linear score $z = w^T x + b$ (the **log-odds**) through the sigmoid into $(0, 1)$, and softmax generalizes it to $K$ mutually exclusive classes.

There is a famous trap: on **linearly separable** data, unregularized maximum likelihood sends $\\|w\\| \\to \\infty$, driving probabilities toward `0.99999` and blowing up test log-loss on the slightest label noise.

Implement three core classification primitives using numerically stable `logaddexp`, `sigmoid`, and `logsumexp` from `cml_lab.utils`:

1. `binary_log_loss_and_grad(X, y, w, b, l2=0.0)` — stable binary cross-entropy $\\frac{1}{n}\\sum (\\operatorname{logaddexp}(0, z_i) - y_i z_i) + \\frac{\\lambda}{2}\\|w\\|_2^2$ and exact gradients `(loss, grad_w, grad_b)` penalizing `w` only.
2. `fit_logistic(X, y, l2=1e-2, lr=0.2, steps=400)` — gradient descent for binary logistic regression returning `(w, b, loss_hist)`.
3. `fit_softmax(X, y, num_classes, l2=1e-2, lr=0.2, steps=400)` — multiclass cross-entropy optimization with `logsumexp` stability returning `(W, b, loss_hist)` where `W` has shape `(d, num_classes)`.
""",
    refs=[],
    reads=[
        dict(t="Google ML Crash Course — Logistic Regression", u="https://developers.google.com/machine-learning/crash-course/logistic-regression"),
        dict(t="Bishop — Pattern Recognition and Machine Learning, Ch. 4.3", u="https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
        dict(t="James, Witten, Hastie, Tibshirani & Taylor — ISLP, Ch. 4", u="https://www.statlearning.com/"),
    ],
    hints=[
        "`binary_log_loss_and_grad`: let `z = X @ w + b`. Stable per-sample cross-entropy is `np.logaddexp(0.0, z) - y * z` (no `log(0)` even when `|z| = 1000`). Add `0.5 * l2 * np.dot(w, w)`. Let `p = sigmoid(z)` and `r = (p - y) / n`; then `grad_w = X.T @ r + l2 * w` and `grad_b = float(np.sum(r))`.",
        "`fit_logistic`: initialize `w = np.zeros(d)`, `b = 0.0`, loop `steps` times calling `binary_log_loss_and_grad`, append `loss`, and step `w -= lr * gw; b -= lr * gb`.",
        "`fit_softmax`: initialize `W = np.zeros((d, num_classes))`, `b = np.zeros(num_classes)`. Compute `Z = X @ W + b` and `lse = logsumexp(Z, axis=1, keepdims=True)`. Loss is `mean(lse[:, 0] - Z[np.arange(n), y]) + 0.5 * l2 * sum(W * W)`. Probabilities are `P = np.exp(Z - lse)`; subtract `1` from `P[np.arange(n), y]` and divide by `n` to form `diff`, then `gW = X.T @ diff + l2 * W` and `gb = np.sum(diff, axis=0)`.",
    ],
    predict=[
        dict(
            id="test_logloss",
            q="On the linearly separable 2D training set with **4% test label noise**, unregularized logistic (`l2 = 0.0`) overfits weights and suffers ~0.35 test log-loss. What test **log-loss** does regularized logistic (`l2 = 0.01`) achieve?",
            lo=0.0, hi=1.0, step=0.02, start=0.42, tol=0.10, unit="",
        ),
        dict(
            id="softmax_acc",
            q="On the 3-class 2D Gaussian blobs benchmark, what test **accuracy** does 3-class softmax regression reach at `l2 = 0.01`?",
            lo=30.0, hi=100.0, step=1.0, start=75.0, tol=8.0, unit="%",
        ),
    ],
    knobs=[dict(id="l2", label="L2 regularization (λ)", options=[0.0, 0.01, 0.5], default=0.01)],
    goal="Unregularized (l2=0) weight norm grows > 2× larger than regularized (l2=0.01) with worse noisy test log-loss, and 3-class softmax exceeds 90% test accuracy.",
    debrief="""
When training classes are **linearly separable**, binary cross-entropy has no finite minimizer: scaling any separating hyperplane $w \\to c \\cdot w$ drives training loss monotonically toward $0$ without bound. With `l2 = 0.0`, gradient descent marches `||w||` past **10**, outputting probabilities like `0.99999`. Every single noisy or surprising test point then incurs a massive `-log(0.00001) ≈ 11` penalty, dragging noisy test log-loss up to **~0.35** despite high accuracy!

Adding mild L2 regularization (**`l2 = 0.01`**) creates a finite minimum around `||w|| ≈ 3.4`. Predicted probabilities stay well-calibrated (`~0.98` instead of `0.99999`), slashing noisy test log-loss in **half** (`~0.17`). Push `l2` too high (**`0.5`**) and the weights shrink below `1.0`, making probabilities underconfident and raising log-loss back up (~0.43).

In 3-class classification, **softmax** with `logsumexp` extends the exact same convex log-linear geometry to $K$ classes, separating the 3 Gaussian blobs cleanly past **95% test accuracy** without any exponent overflow.

**On real data.** The breast cancer training set is also linearly separable, so the unregularized fit again grows overconfident: test log-loss is **0.106**, against **0.074** at `l2 = 0.01`, with the same **97%** accuracy. On real handwritten digits your softmax classifier reaches **~93%** over 10 classes.""",
)
