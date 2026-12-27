import numpy as np
from cml_lab.real import load_breast_cancer, load_digits
from cml_lab.utils import accuracy, binary_log_loss, sigmoid, softmax


def _make_separable_binary(n_tr=120, n_te=400, test_flip=0.04, seed=31):
    rng = np.random.default_rng(seed)
    u = np.array([0.8, 0.6], dtype=np.float64)
    v = np.array([-0.6, 0.8], dtype=np.float64)

    def sample(n):
        half = n // 2
        s_neg = rng.uniform(0.35, 1.8, size=half)
        s_pos = rng.uniform(0.35, 1.8, size=n - half)
        o_neg = rng.normal(0.0, 0.7, size=half)
        o_pos = rng.normal(0.0, 0.7, size=n - half)
        X0 = -s_neg[:, None] * u + o_neg[:, None] * v
        X1 = s_pos[:, None] * u + o_pos[:, None] * v
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(half, dtype=np.float64), np.ones(n - half, dtype=np.float64)])
        perm = rng.permutation(n)
        return X[perm], y[perm]

    X_tr, y_tr = sample(n_tr)
    X_te, y_te = sample(n_te)
    n_flip = int(round(test_flip * n_te))
    if n_flip > 0:
        flip_idx = rng.choice(n_te, size=n_flip, replace=False)
        y_te[flip_idx] = 1.0 - y_te[flip_idx]
    return X_tr, y_tr, X_te, y_te


def _make_3class_blobs(n_per_tr=120, n_per_te=100, seed=32):
    rng = np.random.default_rng(seed)
    centers = [[-2.0, -1.0], [2.0, -1.0], [0.0, 2.2]]

    def sample(n_per):
        xs, ys = [], []
        for k, c in enumerate(centers):
            xs.append(rng.normal(c, 0.85, size=(n_per, 2)))
            ys.append(np.full(n_per, k, dtype=np.int64))
        X = np.vstack(xs)
        y = np.concatenate(ys)
        perm = rng.permutation(len(y))
        return X[perm], y[perm]

    X_tr, y_tr = sample(n_per_tr)
    X_te, y_te = sample(n_per_te)
    return X_tr, y_tr, X_te, y_te


def run(m, lab, l2=0.01):
    X_tr, y_tr, X_te, y_te = _make_separable_binary()

    lab.status("Tracing complete-separation weight growth across L2 penalties", 0.25)
    lab.chart(
        "wnorm",
        "Weight norm ||w|| on linearly separable data (complete separation)",
        "GD step",
        "||w||_2",
    )
    checkpoints = [50, 150, 300, 600, 1000, 1500]
    summary = {}
    for lam, label in ((0.0, "l2 = 0.0 (unregularized)"), (0.01, "l2 = 0.01 (sweet spot)"), (0.5, "l2 = 0.5 (strong L2)")):
        w_f, b_f = None, 0.0
        for stp in checkpoints:
            w_f, b_f, _ = m.fit_logistic(X_tr, y_tr, l2=lam, lr=1.8, steps=stp)
            lab.point("wnorm", label, stp, float(np.linalg.norm(w_f)))
        te_loss, _, _ = m.binary_log_loss_and_grad(X_te, y_te, w_f, b_f, l2=0.0)
        te_probs = sigmoid(X_te @ w_f + b_f)
        summary[lam] = {
            "norm": float(np.linalg.norm(w_f)),
            "logloss": float(te_loss),
            "max_conf": float(np.max(np.maximum(te_probs, 1.0 - te_probs))),
            "acc": 100.0 * accuracy(y_te, (te_probs >= 0.5).astype(np.float64)),
        }

    lab.chart(
        "ll_bar",
        "Noisy test log-loss vs L2 penalty on linearly separable training data",
        "L2 penalty",
        "Test log-loss (lower is better)",
        kind="bar",
    )
    for lam in (0.0, 0.01, 0.5):
        lab.bar("ll_bar", f"l2 = {lam:g}", summary[lam]["logloss"], "test log-loss")

    lab.status("Training 3-class softmax classifier on 2D Gaussian blobs", 0.70)
    X3_tr, y3_tr, X3_te, y3_te = _make_3class_blobs()
    W3, b3, sm_hist = m.fit_softmax(X3_tr, y3_tr, num_classes=3, l2=l2, lr=0.3, steps=400)
    Z3_te = X3_te @ W3 + b3
    P3_te = softmax(Z3_te, axis=1)
    sm_acc = 100.0 * accuracy(y3_te, np.argmax(P3_te, axis=1))
    sm_te_nll = float(-np.mean(np.log(np.clip(P3_te[np.arange(len(y3_te)), y3_te], 1e-12, 1.0))))

    lab.chart(
        "sm_loss",
        f"3-class softmax cross-entropy loss curve (l2 = {l2:g})",
        "GD step",
        "Regularized cross-entropy",
    )
    for s in list(range(1, 30, 2)) + list(range(30, 401, 15)):
        lab.point("sm_loss", "3-class softmax train loss", s, float(sm_hist[s - 1]))

    active = summary.get(l2)
    if active is None:
        w_a, b_a, _ = m.fit_logistic(X_tr, y_tr, l2=l2, lr=1.8, steps=1500)
        ll_a, _, _ = m.binary_log_loss_and_grad(X_te, y_te, w_a, b_a, l2=0.0)
        p_a = sigmoid(X_te @ w_a + b_a)
        active = {
            "norm": float(np.linalg.norm(w_a)),
            "logloss": float(ll_a),
            "max_conf": float(np.max(np.maximum(p_a, 1.0 - p_a))),
            "acc": 100.0 * accuracy(y_te, (p_a >= 0.5).astype(np.float64)),
        }

    lab.metric(f"Binary ||w|| (l2={l2:g})", active["norm"], "", f"l2=0 explodes to {summary[0.0]['norm']:.2f}")
    lab.metric(f"Binary test log-loss (l2={l2:g})", active["logloss"], "", f"l2=0 gives {summary[0.0]['logloss']:.3f}")
    lab.metric("Max predicted confidence", 100.0 * active["max_conf"], "%", f"l2=0 hits {100.0 * summary[0.0]['max_conf']:.4f}%")
    lab.metric("3-class softmax accuracy", sm_acc, "%", f"test NLL = {sm_te_nll:.3f}")

    _real_data(m, lab)
    lab.answer("test_logloss", active["logloss"])
    lab.answer("softmax_acc", sm_acc)

    W3_b, b3_b, _ = m.fit_softmax(X3_tr, y3_tr, num_classes=3, l2=0.01, lr=0.3, steps=400)
    sm_acc_b = 100.0 * accuracy(y3_te, np.argmax(X3_te @ W3_b + b3_b, axis=1))
    ok = (
        summary[0.0]["norm"] > 2.0 * summary[0.01]["norm"]
        and summary[0.0]["logloss"] > summary[0.01]["logloss"]
        and sm_acc_b > 90.0
    )
    lab.goal(
        ok,
        f"l2=0 ||w||={summary[0.0]['norm']:.2f} (>2× l2=0.01 {summary[0.01]['norm']:.2f}), test log-loss {summary[0.0]['logloss']:.3f} -> {summary[0.01]['logloss']:.3f}, softmax acc={sm_acc_b:.1f}%.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_breast_cancer()
    mu, sd = X[:200].mean(axis=0), X[:200].std(axis=0)
    A, C = (X[:200] - mu) / sd, (X[200:] - mu) / sd
    lab.chart("real_wdbc", "Real data: breast cancer diagnosis (200 training tumours, 369 test)", "L2 penalty", "test log-loss", kind="bar")
    ll = {}
    for l2 in (0.0, 0.01, 0.5):
        w, b, _ = m.fit_logistic(A, y[:200], l2=l2, lr=0.5, steps=2000)
        p = sigmoid(C @ w + b)
        ll[l2] = (binary_log_loss(y[200:], p), 100.0 * accuracy(y[200:], p >= 0.5))
        lab.bar("real_wdbc", f"l2 = {l2:g} ({ll[l2][1]:.1f}% accurate)", ll[l2][0], "test log-loss")
    D, d = load_digits()
    W, b, _ = m.fit_softmax(D[:1000], d[:1000], 10, l2=0.001, lr=0.5, steps=200)
    acc = 100.0 * accuracy(d[1000:], np.argmax(D[1000:] @ W + b, axis=1))
    lab.metric("Breast cancer: log-loss, l2 = 0.01", ll[0.01][0], "", f"unregularized {ll[0.0][0]:.3f}; accuracy {ll[0.01][1]:.1f}% vs {ll[0.0][1]:.1f}%")
    lab.metric("Handwritten digits: softmax accuracy", acc, "%", "10 classes, 797 test images")
