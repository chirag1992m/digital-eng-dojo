import numpy as np
from cml_lab.real import load_breast_cancer
from cml_lab.utils import accuracy, train_test_split


def _ols_classify(X_tr, y_tr, X_te):
    A = np.column_stack([X_tr, np.ones(len(X_tr))])
    theta, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
    scores = X_te @ theta[:-1] + theta[-1]
    return np.where(scores >= 0.0, 1.0, -1.0), theta[:-1], float(theta[-1])


def run(m, lab, C=1.0):
    rng = np.random.default_rng(12)
    n_each = 180
    X_pos = rng.normal([1.25, 1.25], 1.0, size=(n_each, 2))
    X_neg = rng.normal([-1.25, -1.25], 1.0, size=(n_each, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(n_each), -np.ones(n_each)])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.33, seed=12)

    lab.status("Sweeping slack penalty C on soft-margin Gaussians", 0.2)
    lab.chart(
        "c_margin",
        "Geometric margin (1 / ||w||) vs slack penalty C",
        "C",
        "geometric margin 1 / ||w||",
        logx=True,
    )
    lab.chart(
        "c_sv_acc",
        "Support-vector fraction & test accuracy vs C",
        "C",
        "percentage (%)",
        logx=True,
    )

    cs = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 50.0]
    res = {}
    for idx_c, cv in enumerate(cs):
        lab.status(f"Fitting Linear SVM at C = {cv}", 0.2 + 0.5 * (idx_c / len(cs)))
        w, b, _ = m.fit_linear_svm(X_tr, y_tr, C=cv, steps=1000, lr=0.1, seed=0)
        margin = float(m.geometric_margin(w))
        sv_pct = 100.0 * len(m.find_support_vectors(X_tr, y_tr, w, b, tol=1e-2)) / len(X_tr)
        preds = np.where(X_te @ w + b >= 0.0, 1.0, -1.0)
        acc = 100.0 * accuracy(y_te, preds)
        res[cv] = (margin, sv_pct, acc)
        lab.point("c_margin", "margin 1 / ||w||", cv, margin)
        lab.point("c_sv_acc", "support vectors (%)", cv, sv_pct)
        lab.point("c_sv_acc", "test accuracy (%)", cv, acc)

    lab.status("Testing outlier resistance: Linear SVM vs Least Squares", 0.8)
    rng_o = np.random.default_rng(19)
    X_neg_tr = rng_o.normal([-1.5, 0.0], 0.38, size=(60, 2))
    X_pos_tr = rng_o.normal([1.5, 0.0], 0.38, size=(40, 2))
    X_out_tr = rng_o.normal([16.0, 0.0], 0.38, size=(20, 2))
    Xo_tr_clean = np.vstack([X_neg_tr, rng_o.normal([1.5, 0.0], 0.38, size=(60, 2))])
    yo_tr_clean = np.concatenate([-np.ones(60), np.ones(60)])
    Xo_tr_out = np.vstack([X_neg_tr, X_pos_tr, X_out_tr])
    yo_tr_out = np.concatenate([-np.ones(60), np.ones(60)])
    Xo_te = np.vstack([
        rng_o.normal([-1.5, 0.0], 0.38, size=(100, 2)),
        rng_o.normal([1.5, 0.0], 0.38, size=(100, 2)),
    ])
    yo_te = np.concatenate([-np.ones(100), np.ones(100)])

    w_clean, b_clean, _ = m.fit_linear_svm(Xo_tr_clean, yo_tr_clean, C=2.0, steps=900, lr=0.1, seed=0)
    w_out, b_out, _ = m.fit_linear_svm(Xo_tr_out, yo_tr_out, C=2.0, steps=900, lr=0.1, seed=0)
    svm_clean_acc = 100.0 * accuracy(yo_te, np.where(Xo_te @ w_clean + b_clean >= 0.0, 1.0, -1.0))
    svm_out_acc = 100.0 * accuracy(yo_te, np.where(Xo_te @ w_out + b_out >= 0.0, 1.0, -1.0))

    ols_clean_p, _, _ = _ols_classify(Xo_tr_clean, yo_tr_clean, Xo_te)
    ols_out_p, w_ols_out, b_ols_out = _ols_classify(Xo_tr_out, yo_tr_out, Xo_te)
    ols_clean_acc = 100.0 * accuracy(yo_te, ols_clean_p)
    ols_out_acc = 100.0 * accuracy(yo_te, ols_out_p)

    lab.chart(
        "outlier_bar",
        "Clean vs +20 far-away easy outliers at x = +16 (test accuracy)",
        "dataset",
        "test accuracy (%)",
        kind="bar",
    )
    lab.bar("outlier_bar", "Clean clusters", svm_clean_acc, "Linear SVM (hinge)")
    lab.bar("outlier_bar", "Clean clusters", ols_clean_acc, "Least Squares (L2)")
    lab.bar("outlier_bar", "+20 easy outliers", svm_out_acc, "Linear SVM (hinge)")
    lab.bar("outlier_bar", "+20 easy outliers", ols_out_acc, "Least Squares (L2)")

    m_sel, sv_sel, acc_sel = res.get(C, res[1.0])
    m_01, sv_01, _ = res[0.1]
    m_1, _, _ = res[1.0]
    m_20, sv_20, _ = res[20.0]

    lab.metric(f"Margin at C={C}", m_sel, "", f"SVs = {sv_sel:.1f}%, acc = {acc_sel:.1f}%")
    lab.metric("SVs at C=0.1 -> C=20", sv_20, "%", f"dropped {sv_01 - sv_20:.1f} pp from {sv_01:.1f}%")
    lab.metric("SVM under easy outliers", svm_out_acc, "%", f"boundary x ≈ {-b_out / max(abs(w_out[0]), 1e-9):.2f}")
    lab.metric("OLS under easy outliers", ols_out_acc, "%", f"dragged to x ≈ {-b_ols_out / max(abs(w_ols_out[0]), 1e-9):.2f}")

    _real_data(m, lab)
    lab.answer("sv_pct_20", sv_20)
    lab.answer("ols_out_acc", ols_out_acc)

    ok = (m_01 > m_1 > m_20) and ((sv_01 - sv_20) > 30.0) and ((svm_out_acc - ols_out_acc) > 30.0)
    lab.goal(
        ok,
        f"Margin shrank {m_01:.2f} -> {m_1:.2f} -> {m_20:.2f}, SVs fell {sv_01:.1f}% -> {sv_20:.1f}%, and SVM ({svm_out_acc:.1f}%) beat OLS ({ols_out_acc:.1f}%) under easy outliers.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_breast_cancer()
    s = 2.0 * y - 1.0
    mu, sd = X[:300].mean(axis=0), X[:300].std(axis=0)
    A, C = (X[:300] - mu) / sd, (X[300:] - mu) / sd
    lab.chart("real_wdbc", "Real data: linear SVM on breast cancer (300 training tumours, 269 test)", "C", "%", logx=True)
    out = {}
    for c in (0.1, 0.3, 1.0, 3.0, 10.0, 20.0):
        w, b = m.fit_linear_svm(A, s[:300], C=c)[:2]
        sv = 100.0 * float(np.mean(s[:300] * (A @ w + b) <= 1.01))
        out[c] = (100.0 * accuracy(s[300:], np.where(C @ w + b >= 0, 1.0, -1.0)), sv)
        lab.point("real_wdbc", "test accuracy", c, out[c][0])
        lab.point("real_wdbc", "support vectors", c, sv)
    lab.metric("Breast cancer: accuracy at C = 20", out[20.0][0], "%", f"{out[20.0][1]:.0f}% of tumours are support vectors; C = 0.1 gives {out[0.1][0]:.1f}% with {out[0.1][1]:.0f}%")
