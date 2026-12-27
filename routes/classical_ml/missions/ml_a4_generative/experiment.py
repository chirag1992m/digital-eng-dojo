import numpy as np
from cml_lab.real import load_breast_cancer
from cml_lab.utils import accuracy, sigmoid, standardize_apply, standardize_fit


def _fit_logreg(X_tr, y_tr, X_te, l2=1e-3, lr=0.6, steps=260):
    mean, std = standardize_fit(X_tr)
    Xs = standardize_apply(X_tr, mean, std)
    Xte_s = standardize_apply(X_te, mean, std)
    n, d = Xs.shape
    yf = y_tr.astype(np.float64)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(Xs @ w + b)
        r = (p - yf) / n
        w -= lr * (Xs.T @ r + l2 * w)
        b -= lr * float(np.sum(r))
    return (sigmoid(Xte_s @ w + b) >= 0.5).astype(np.int64)


def _fit_logreg_mle(X_tr, y_tr, X_te, l2=1e-4, iters=25):
    """Converged (Newton) logistic regression: the discriminative MLE that Ng & Jordan compare against."""
    mean, std = standardize_fit(X_tr)
    A = np.column_stack([standardize_apply(X_tr, mean, std), np.ones(len(X_tr))])
    A_te = np.column_stack([standardize_apply(X_te, mean, std), np.ones(len(X_te))])
    reg = l2 * np.eye(A.shape[1])
    th = np.zeros(A.shape[1], dtype=np.float64)
    for _ in range(iters):
        p = sigmoid(A @ th)
        g = A.T @ (p - y_tr) / len(y_tr) + reg @ th
        H = (A.T * (p * (1.0 - p))) @ A / len(y_tr) + reg
        th -= np.linalg.solve(H, g)
    return (sigmoid(A_te @ th) >= 0.5).astype(np.int64)


def _sample_equal_cov(n, rng, d=14):
    half = n // 2
    X0 = rng.normal(0.0, 1.0, size=(half, d))
    X1 = rng.normal(0.62, 1.0, size=(n - half, d))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(n - half, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def _sample_crossed_cov(n, rng):
    half = n // 2
    L0 = np.linalg.cholesky(np.array([[3.5, 2.8], [2.8, 2.5]]))
    L1 = np.linalg.cholesky(np.array([[3.5, -2.8], [-2.8, 2.5]]))
    X0 = rng.normal(0.0, 1.0, size=(half, 2)) @ L0.T
    X1 = rng.normal(0.0, 1.0, size=(n - half, 2)) @ L1.T
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(n - half, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def _sample_correlated_nb(n, rng):
    half = n // 2
    L = np.linalg.cholesky(np.array([[2.0, 1.85], [1.85, 2.0]]))
    X0 = rng.normal(0.0, 1.0, size=(half, 2)) @ L.T + np.array([-0.8, 0.0])
    X1 = rng.normal(0.0, 1.0, size=(n - half, 2)) @ L.T + np.array([0.8, 0.0])
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(n - half, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def _sample_skewed_bimodal(n, rng, d=6):
    half = n // 2
    n1 = n - half
    X0 = rng.normal(0.0, 1.0, size=(half, d))
    X0[:, 0] = rng.normal(-1.2, 0.7, size=half)
    X1 = rng.normal(0.0, 1.0, size=(n1, d))
    far = rng.random(n1) < 0.35
    X1[:, 0] = np.where(far, rng.normal(9.0, 1.0, size=n1), rng.normal(0.5, 0.6, size=n1))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def _eval_scenario(m, sampler, n_tr=400, n_te=800, seed=44):
    rng = np.random.default_rng(seed)
    X_tr, y_tr = sampler(n_tr, rng)
    X_te, y_te = sampler(n_te, rng)
    nb_acc = 100.0 * accuracy(y_te, m.GaussianNB().fit(X_tr, y_tr).predict(X_te))
    lda_acc = 100.0 * accuracy(y_te, m.LDA(reg=0.05).fit(X_tr, y_tr).predict(X_te))
    qda_acc = 100.0 * accuracy(y_te, m.QDA(reg=0.05).fit(X_tr, y_tr).predict(X_te))
    lr_acc = 100.0 * accuracy(y_te, _fit_logreg(X_tr, y_tr, X_te, l2=1e-3))
    return {"GaussianNB": nb_acc, "LDA": lda_acc, "QDA": qda_acc, "Logistic": lr_acc}


def run(m, lab, scenario="crossed_cov"):
    samplers = {
        "equal_cov": ("14D shared-covariance Gaussian", _sample_equal_cov),
        "crossed_cov": ("2D crossed ellipses (same mean)", _sample_crossed_cov),
        "correlated_nb": ("2D strongly correlated Gaussian", _sample_correlated_nb),
    }
    title_sc, fn_sc = samplers.get(scenario, samplers["crossed_cov"])

    lab.status(f"Evaluating GaussianNB, LDA, QDA, and Logistic on {scenario}", 0.20)
    active_res = _eval_scenario(m, fn_sc, n_tr=400, n_te=800, seed=44)
    crossed_res = active_res if scenario == "crossed_cov" else _eval_scenario(m, _sample_crossed_cov, n_tr=400, n_te=800, seed=44)

    lab.chart(
        "sc_bar",
        f"Test accuracy by classifier — {title_sc} (n = 400)",
        "classifier",
        "Test accuracy (%)",
        kind="bar",
    )
    for name in ("GaussianNB", "LDA", "QDA", "Logistic"):
        lab.bar("sc_bar", name, active_res[name], "accuracy")

    lab.status("Running Ng & Jordan (2001) learning curves on 14D Gaussian", 0.50)
    ns = [20, 30, 50, 100, 200, 400]
    lab.chart(
        "ng_gauss",
        "Ng & Jordan Regime 1: 14D shared-cov Gaussian (generative wins at tiny n)",
        "training sample size n",
        "Test accuracy (%)",
        logx=True,
    )
    rng_g = np.random.default_rng(101)
    Xg_te, yg_te = _sample_equal_cov(1000, rng_g)
    g_n30 = {"LDA": 0.0, "Logistic": 0.0, "GaussianNB": 0.0}
    for n in ns:
        trials = 18 if n <= 50 else 10
        acc_nb, acc_lda, acc_lr = [], [], []
        for t in range(trials):
            X_tr, y_tr = _sample_equal_cov(n, np.random.default_rng(200 + n * 31 + t))
            acc_nb.append(100.0 * accuracy(yg_te, m.GaussianNB().fit(X_tr, y_tr).predict(Xg_te)))
            acc_lda.append(100.0 * accuracy(yg_te, m.LDA(reg=0.5).fit(X_tr, y_tr).predict(Xg_te)))
            acc_lr.append(100.0 * accuracy(yg_te, _fit_logreg_mle(X_tr, y_tr, Xg_te)))
        m_nb, m_lda, m_lr = float(np.mean(acc_nb)), float(np.mean(acc_lda)), float(np.mean(acc_lr))
        lab.point("ng_gauss", "GaussianNB", n, m_nb)
        lab.point("ng_gauss", "LDA", n, m_lda)
        lab.point("ng_gauss", "Logistic Regression", n, m_lr)
        if n == 30:
            g_n30 = {"LDA": m_lda, "Logistic": m_lr, "GaussianNB": m_nb}

    lab.status("Running Ng & Jordan Regime 2 on skewed bimodal non-Gaussian data", 0.80)
    lab.chart(
        "ng_skew",
        "Ng & Jordan Regime 2: Skewed bimodal non-Gaussian (discriminative wins at large n)",
        "training sample size n",
        "Test accuracy (%)",
        logx=True,
    )
    rng_s = np.random.default_rng(303)
    Xs_te, ys_te = _sample_skewed_bimodal(1000, rng_s)
    s_n400 = {"LDA": 0.0, "Logistic": 0.0}
    for n in ns:
        trials = 12 if n <= 100 else 8
        acc_lda, acc_qda, acc_lr = [], [], []
        for t in range(trials):
            X_tr, y_tr = _sample_skewed_bimodal(n, np.random.default_rng(500 + n * 17 + t))
            acc_lda.append(100.0 * accuracy(ys_te, m.LDA(reg=0.05).fit(X_tr, y_tr).predict(Xs_te)))
            acc_qda.append(100.0 * accuracy(ys_te, m.QDA(reg=0.05).fit(X_tr, y_tr).predict(Xs_te)))
            acc_lr.append(100.0 * accuracy(ys_te, _fit_logreg(X_tr, y_tr, Xs_te, l2=1e-3)))
        m_lda, m_qda, m_lr = float(np.mean(acc_lda)), float(np.mean(acc_qda)), float(np.mean(acc_lr))
        lab.point("ng_skew", "LDA", n, m_lda)
        lab.point("ng_skew", "QDA", n, m_qda)
        lab.point("ng_skew", "Logistic Regression", n, m_lr)
        if n == 400:
            s_n400 = {"LDA": m_lda, "Logistic": m_lr}

    lab.metric(f"QDA accuracy ({scenario})", active_res["QDA"], "%", f"LDA = {active_res['LDA']:.1f}%, NB = {active_res['GaussianNB']:.1f}%")
    lab.metric("14D Gaussian @ n=30 (LDA)", g_n30["LDA"], "%", f"vs Logistic {g_n30['Logistic']:.1f}% (NB {g_n30['GaussianNB']:.1f}%)")
    lab.metric("Skewed bimodal @ n=400 (LDA)", s_n400["LDA"], "%", f"vs Logistic {s_n400['Logistic']:.1f}%")
    lab.metric("Crossed ellipses (QDA − LDA)", crossed_res["QDA"] - crossed_res["LDA"], "pp", f"QDA {crossed_res['QDA']:.1f}% vs LDA {crossed_res['LDA']:.1f}%")

    _real_data(m, lab)
    lab.answer("qda_acc", active_res["QDA"])
    lab.answer("lda_skew_acc", s_n400["LDA"])

    ok = (
        g_n30["LDA"] > g_n30["Logistic"]
        and s_n400["Logistic"] - s_n400["LDA"] > 15.0
        and crossed_res["QDA"] - crossed_res["LDA"] > 30.0
    )
    lab.goal(
        ok,
        f"n=30 Gauss: LDA {g_n30['LDA']:.1f}% > LR {g_n30['Logistic']:.1f}%; n=400 skew: LR {s_n400['Logistic']:.1f}% vs LDA {s_n400['LDA']:.1f}%; crossed: QDA {crossed_res['QDA']:.1f}% vs LDA {crossed_res['LDA']:.1f}%.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_breast_cancer()
    lab.chart("real_wdbc", "Real data: breast cancer diagnosis, accuracy vs training size (mean of 10 splits)", "training tumours", "test accuracy (%)", logx=True)
    out = {}
    for n in (20, 40, 80, 160, 400):
        acc = {}
        for s in range(10):
            i = np.random.default_rng(s).permutation(len(X))
            mu, sd = standardize_fit(X[i[:n]])
            A, C = standardize_apply(X[i[:n]], mu, sd), standardize_apply(X[i[n:]], mu, sd)
            for name, clf in (("Naive Bayes", m.GaussianNB()), ("LDA", m.LDA()), ("QDA", m.QDA())):
                acc.setdefault(name, []).append(accuracy(y[i[n:]], clf.fit(A, y[i[:n]]).predict(C)))
        for name, v in acc.items():
            out[name, n] = 100.0 * float(np.mean(v))
            lab.point("real_wdbc", name, n, out[name, n])
    lab.metric("Breast cancer: Naive Bayes at n = 20", out["Naive Bayes", 20], "%", f"LDA {out['LDA', 20]:.1f}%, QDA {out['QDA', 20]:.1f}%")
    lab.metric("Breast cancer: LDA at n = 400", out["LDA", 400], "%", f"Naive Bayes {out['Naive Bayes', 400]:.1f}%, QDA {out['QDA', 400]:.1f}%")
