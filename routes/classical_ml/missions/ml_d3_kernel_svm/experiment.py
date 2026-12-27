import numpy as np
from cml_lab.real import load_digits
from cml_lab.datasets import make_concentric_circles
from cml_lab.utils import accuracy, train_test_split


def run(m, lab, gamma=1.5):
    X, y01 = make_concentric_circles(n=240, noise=0.08, factor=0.45, seed=11)
    y = np.where(y01 == 1, 1, -1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=11)

    lab.status("Fitting Linear, Polynomial, and RBF kernel classifiers", 0.2)
    a_lin, b_lin, sv_lin = m.dual_svm_fit(X_tr, y_tr, C=1.5, kernel="linear", max_iter=150)
    lin_acc = 100.0 * accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_lin, b_lin, X_te, kernel="linear"))

    a_poly, b_poly, _ = m.dual_svm_fit(X_tr, y_tr, C=2.0, kernel="poly", gamma=1.0, degree=2, coef0=1.0, max_iter=200)
    poly_acc = 100.0 * accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_poly, b_poly, X_te, kernel="poly", gamma=1.0, degree=2, coef0=1.0))

    a_sel, b_sel, sv_sel = m.dual_svm_fit(X_tr, y_tr, C=2.0, kernel="rbf", gamma=gamma, max_iter=220)
    rbf_sel_acc = 100.0 * accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_sel, b_sel, X_te, kernel="rbf", gamma=gamma))
    kr_sel_scores = m.kernel_ridge_fit_predict(X_tr, y_tr.astype(np.float64), X_te, lam=1e-2, kernel="rbf", gamma=gamma)
    kr_sel_acc = 100.0 * accuracy(y_te, np.where(kr_sel_scores >= 0.0, 1, -1))

    lab.chart(
        "kernel_cmp",
        "Concentric circles test accuracy by kernel",
        "classifier",
        "test accuracy (%)",
        kind="bar",
        ref={"y": 50.0, "label": "random guess"},
    )
    lab.bar("kernel_cmp", "Linear Dual SVM", lin_acc, "test acc")
    lab.bar("kernel_cmp", "Poly (deg=2) SVM", poly_acc, "test acc")
    lab.bar("kernel_cmp", f"RBF Dual SVM (g={gamma})", rbf_sel_acc, "test acc")
    lab.bar("kernel_cmp", f"RBF Kernel Ridge (g={gamma})", kr_sel_acc, "test acc")

    lab.status("Sweeping RBF gamma from underfit (0.05) to memorization (50.0)", 0.5)
    lab.chart(
        "gamma_acc",
        "RBF bandwidth sweep: train vs test accuracy on concentric circles",
        "gamma",
        "accuracy (%)",
        logx=True,
    )
    lab.chart(
        "gamma_sv",
        "Support-vector fraction (%) vs RBF gamma",
        "gamma",
        "support vectors (%)",
        logx=True,
    )

    gammas = [0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 50.0]
    bench_svm, bench_kr = 0.0, 0.0
    for idx_g, g in enumerate(gammas):
        lab.status(f"Sweeping gamma = {g}", 0.5 + 0.45 * (idx_g / len(gammas)))
        ag, bg, svg = m.dual_svm_fit(X_tr, y_tr, C=2.0, kernel="rbf", gamma=g, max_iter=200)
        tr_acc = 100.0 * accuracy(y_tr, m.dual_svm_predict(X_tr, y_tr, ag, bg, X_tr, kernel="rbf", gamma=g))
        te_acc = 100.0 * accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, ag, bg, X_te, kernel="rbf", gamma=g))
        kr_s = m.kernel_ridge_fit_predict(X_tr, y_tr.astype(np.float64), X_te, lam=1e-2, kernel="rbf", gamma=g)
        kr_acc = 100.0 * accuracy(y_te, np.where(kr_s >= 0.0, 1, -1))
        sv_pct = 100.0 * len(svg) / len(X_tr)

        lab.point("gamma_acc", "RBF SVM train", g, tr_acc)
        lab.point("gamma_acc", "RBF SVM test", g, te_acc)
        lab.point("gamma_acc", "RBF Kernel Ridge test", g, kr_acc)
        lab.point("gamma_sv", "support vectors (%)", g, sv_pct)
        if g == 1.5:
            bench_svm, bench_kr = te_acc, kr_acc

    lab.metric("Linear Dual SVM acc", lin_acc, "%", f"{len(sv_lin)}/{len(X_tr)} SVs (trapped ~50%)")
    lab.metric(f"RBF Dual SVM (g={gamma})", rbf_sel_acc, "%", f"{len(sv_sel)}/{len(X_tr)} SVs ({100 * len(sv_sel) / len(X_tr):.0f}%)")
    lab.metric(f"RBF Kernel Ridge (g={gamma})", kr_sel_acc, "%", "exact (K + lam*I)^-1 y")
    lab.metric("Poly (deg=2) Dual SVM", poly_acc, "%", "implicit r^2 feature")

    _real_data(m, lab)
    lab.answer("lin_acc", lin_acc)
    lab.answer("rbf_acc", rbf_sel_acc)

    ok = (lin_acc < 65.0) and (bench_svm >= 95.0) and (bench_kr >= 95.0)
    lab.goal(
        ok,
        f"Linear SVM = {lin_acc:.1f}% (<65%), while RBF Dual SVM = {bench_svm:.1f}% and Kernel Ridge = {bench_kr:.1f}% at gamma=1.5 (>=95%).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, d = load_digits(classes=[3, 5, 8, 9])
    y = np.where((d == 3) | (d == 9), 1, -1)
    A, C, ya, yt = X[:200], X[200:], y[:200], y[200:]
    lab.chart("real_digits", "Real data: digits {3, 9} vs {5, 8}, RBF SVM bandwidth sweep (200 training images)", "gamma", "%", logx=True)
    al, b, _ = m.dual_svm_fit(A, ya, C=2.0, kernel="linear", max_iter=150)
    lin = 100.0 * accuracy(yt, m.dual_svm_predict(A, ya, al, b, C, kernel="linear"))
    out = {}
    for g in (0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0):
        al, b, sv = m.dual_svm_fit(A, ya, C=2.0, kernel="rbf", gamma=g, max_iter=150)
        out[g] = 100.0 * accuracy(yt, m.dual_svm_predict(A, ya, al, b, C, kernel="rbf", gamma=g))
        lab.point("real_digits", "test accuracy", g, out[g])
        lab.point("real_digits", "linear SVM accuracy", g, lin)
        lab.point("real_digits", "support vectors", g, 100.0 * len(sv) / len(A))
    lab.metric("Digits: RBF accuracy at gamma = 0.2", out[0.2], "%", f"linear {lin:.1f}%; gamma = 3 memorizes and drops to {out[3.0]:.1f}%")
