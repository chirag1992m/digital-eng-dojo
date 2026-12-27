import numpy as np
from cml_lab.real import load_digits
from cml_lab.datasets import make_concentric_circles, make_two_moons
from cml_lab.utils import accuracy, standardize_apply, standardize_fit, train_test_split


def run(m, lab, k=5):
    rng = np.random.default_rng(7)
    dims = [2, 5, 10, 25, 50, 100]

    lab.status("Measuring distance concentration across dimensions", 0.2)
    lab.chart(
        "curse_conc",
        "Distance concentration d_min / d_max in [0, 1]^d (250 points)",
        "dimension d",
        "mean d_min / d_max (%)",
        logx=True,
        ref={"y": 100.0, "label": "all points equidistant"},
    )
    lab.chart(
        "curse_acc",
        "k-NN accuracy: 2 concentric-circle features + (d - 2) noise features",
        "total dimension d",
        "test accuracy (%)",
        logx=True,
        ref={"y": 50.0, "label": "coin-flip floor"},
    )

    X_sig, y_sig = make_concentric_circles(n=600, noise=0.09, factor=0.45, seed=7)
    X_tr_s, X_te_s, y_tr, y_te = train_test_split(X_sig, y_sig, test_size=0.30, seed=7)
    mu, sd = standardize_fit(X_tr_s)
    X_tr_s = standardize_apply(X_tr_s, mu, sd)
    X_te_s = standardize_apply(X_te_s, mu, sd)
    noise_tr = rng.normal(0.0, 1.0, size=(len(X_tr_s), max(dims) - 2))
    noise_te = rng.normal(0.0, 1.0, size=(len(X_te_s), max(dims) - 2))

    conc_by_d = {}
    acc5_by_d = {}
    acck_by_d = {}
    for idx_d, d in enumerate(dims):
        lab.status(f"Evaluating dimension d = {d}", 0.2 + 0.45 * (idx_d / len(dims)))
        U = rng.uniform(0.0, 1.0, size=(250, d))
        G = rng.normal(0.0, 1.0, size=(250, d))
        cu = float(m.distance_concentration(U))
        cg = float(m.distance_concentration(G))
        conc_by_d[d] = cu
        lab.point("curse_conc", "Uniform [0, 1]^d", d, 100.0 * cu)
        lab.point("curse_conc", "Gaussian N(0, I_d)", d, 100.0 * cg)

        if d == 2:
            Xtr_d, Xte_d = X_tr_s, X_te_s
        else:
            Xtr_d = np.hstack([X_tr_s, noise_tr[:, : d - 2]])
            Xte_d = np.hstack([X_te_s, noise_te[:, : d - 2]])
        p5 = m.knn_predict(Xtr_d, y_tr, Xte_d, k=5, weights="uniform")
        acc5 = 100.0 * accuracy(y_te, p5)
        acc5_by_d[d] = acc5
        lab.point("curse_acc", "5-NN uniform", d, acc5)

        pk_u = m.knn_predict(Xtr_d, y_tr, Xte_d, k=k, weights="uniform")
        pk_d = m.knn_predict(Xtr_d, y_tr, Xte_d, k=k, weights="distance")
        acck_u = 100.0 * accuracy(y_te, pk_u)
        acck_d = 100.0 * accuracy(y_te, pk_d)
        acck_by_d[d] = acck_u
        if k != 5:
            lab.point("curse_acc", f"{k}-NN uniform", d, acck_u)
        lab.point("curse_acc", f"{k}-NN distance-weighted", d, acck_d)

    lab.status("Comparing uniform vs distance-weighted k-NN across k", 0.78)
    X_m, y_m = make_two_moons(n=480, noise=0.22, seed=42)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(X_m, y_m, test_size=0.30, seed=42)
    lab.chart(
        "k_sweep",
        "Uniform vs distance-weighted k-NN on noisy two moons",
        "neighbors k",
        "test accuracy (%)",
    )
    ks = [1, 3, 5, 7, 11, 15, 21, 25]
    moon_u_k, moon_d_k = 0.0, 0.0
    for kv in ks:
        au = 100.0 * accuracy(ym_te, m.knn_predict(Xm_tr, ym_tr, Xm_te, k=kv, weights="uniform"))
        ad = 100.0 * accuracy(ym_te, m.knn_predict(Xm_tr, ym_tr, Xm_te, k=kv, weights="distance"))
        lab.point("k_sweep", "uniform weights", kv, au)
        lab.point("k_sweep", "distance weights (1/d)", kv, ad)
        if kv == k:
            moon_u_k, moon_d_k = au, ad

    conc_2 = 100.0 * conc_by_d[2]
    conc_100 = 100.0 * conc_by_d[100]
    acc5_2 = acc5_by_d[2]
    acc5_100 = acc5_by_d[100]

    lab.metric("d_min / d_max (d=2)", conc_2, "%", "nearest is ~30x closer than farthest")
    lab.metric("d_min / d_max (d=100)", conc_100, "%", "distances concentrate tightly")
    lab.metric("5-NN acc (d=2 -> d=100)", acc5_100, "%", f"dropped {acc5_2 - acc5_100:.1f} pp from {acc5_2:.1f}%")
    lab.metric(f"Two-moons ({k}-NN weighted)", moon_d_k, "%", f"uniform = {moon_u_k:.1f}%")

    _real_data(m, lab)
    lab.answer("conc_100", conc_100)
    lab.answer("acc_100", acc5_100)

    ok = (conc_2 < 15.0) and (conc_100 > 65.0) and (acc5_2 > 90.0) and ((acc5_2 - acc5_100) > 25.0)
    lab.goal(
        ok,
        f"d_min/d_max climbed from {conc_2:.1f}% (d=2) to {conc_100:.1f}% (d=100); 5-NN accuracy fell from {acc5_2:.1f}% to {acc5_100:.1f}%.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_digits()
    rng = np.random.default_rng(0)
    lab.chart("real_digits", "Real data: 5-NN on handwritten digits as junk columns are added (1000 train, 797 test)", "random columns appended to 64 pixels", "test accuracy (%)")
    out = {}
    for extra in (0, 50, 100, 250, 500, 1000, 2000):
        Z = np.hstack([X, rng.uniform(0.0, 1.0, size=(len(X), extra))])
        out[extra] = 100.0 * accuracy(y[1000:], m.knn_predict(Z[:1000], y[:1000], Z[1000:], k=5))
        lab.point("real_digits", "5-NN", extra, out[extra])
    ratio = float(m.distance_concentration(X[:300]))
    lab.metric("Digits: 5-NN accuracy", out[0], "%", f"{out[2000]:.1f}% after appending 2000 random columns")
    lab.metric("Digits: d_min / d_max in 64 dimensions", 100.0 * ratio, "%", "uniform noise in 50 dimensions is near 64%")
