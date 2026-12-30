import numpy as np
from cml_lab.real import load_digits
from cml_lab.datasets import make_concentric_circles, make_two_moons
from cml_lab.utils import pairwise_sq_dists


def _kmeans_2(X, n_init=8, seed=0):
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    best_in = np.inf
    best_lbl = np.zeros(n, dtype=np.int64)
    row_idx = np.arange(n)
    for r in range(n_init):
        rng = np.random.default_rng(seed + r)
        c = X[rng.choice(n, size=2, replace=False)].copy()
        for _ in range(60):
            dsq = pairwise_sq_dists(X, c)
            lbl = np.argmin(dsq, axis=1)
            nc = np.array([X[lbl == k].mean(axis=0) if np.any(lbl == k) else c[k] for k in range(2)])
            if np.max(np.sum((nc - c) ** 2, axis=1)) < 1e-10:
                c = nc
                break
            c = nc
        dsq = pairwise_sq_dists(X, c)
        lbl = np.argmin(dsq, axis=1).astype(np.int64)
        inert = float(np.sum(dsq[row_idx, lbl]))
        if inert < best_in:
            best_in = inert
            best_lbl = lbl
    return best_lbl


def _binary_acc(y_true, y_pred):
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    return 100.0 * max(float(np.mean(y_p == y_t)), float(np.mean(y_p == (1 - y_t))))


def _eval_manifold(m, name):
    if name == "moons":
        X, y = make_two_moons(n=240, noise=0.05, seed=0)
        eps = 0.22
        angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        outliers = np.column_stack([0.5 + 2.4 * np.cos(angles), 0.25 + 2.1 * np.sin(angles)])
    else:
        X, y = make_concentric_circles(n=240, noise=0.05, factor=0.45, seed=0)
        eps = 0.24
        angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        outliers = np.column_stack([2.0 * np.cos(angles), 2.0 * np.sin(angles)])

    lbl_km = _kmeans_2(X, seed=0)
    lbl_ward = m.agglomerative_ward(X, n_clusters=2)
    lbl_db = m.dbscan_fit(X, eps=eps, min_pts=5)
    lbl_sp = m.spectral_cluster(X, n_clusters=2, gamma=40.0, seed=0)

    X_aug = np.vstack([X, outliers])
    lbl_db_aug = m.dbscan_fit(X_aug, eps=eps, min_pts=5)
    outlier_recall = 100.0 * float(np.mean(lbl_db_aug[len(X):] == -1))

    return dict(
        X=X, y=y, X_aug=X_aug,
        lbl_km=lbl_km, lbl_ward=lbl_ward, lbl_db=lbl_db, lbl_sp=lbl_sp, lbl_db_aug=lbl_db_aug,
        acc_km=_binary_acc(y, lbl_km),
        acc_ward=_binary_acc(y, lbl_ward),
        acc_db=_binary_acc(y, lbl_db),
        acc_sp=_binary_acc(y, lbl_sp),
        outlier_recall=outlier_recall,
    )


def run(m, lab, dataset="moons"):
    lab.status("Benchmarking k-Means, Ward, DBSCAN & Spectral on two moons", 0.3)
    res_moons = _eval_manifold(m, "moons")
    lab.status("Benchmarking k-Means, Ward, DBSCAN & Spectral on concentric circles", 0.65)
    res_circles = _eval_manifold(m, "circles")
    active = res_moons if dataset == "moons" else res_circles
    title_name = "two moons" if dataset == "moons" else "concentric circles"

    lab.status("Plotting manifold partitions & outlier detection", 0.9)
    lab.chart(
        "acc_bar",
        "Clustering accuracy across curved manifolds (%)",
        "algorithm",
        "clustering accuracy (%)",
        kind="bar",
        ref={"y": 95.0, "label": "95% target"},
    )
    for algo, k in (("k-Means", "acc_km"), ("Ward", "acc_ward"), ("DBSCAN", "acc_db"), ("Spectral", "acc_sp")):
        lab.bar("acc_bar", algo, res_moons[k], "Two moons")
        lab.bar("acc_bar", algo, res_circles[k], "Concentric circles")

    lab.chart(
        "km_vs_spec",
        f"k-Means (linear cut: {active['acc_km']:.1f}%) on {title_name}",
        "x1",
        "x2",
        kind="scatter",
    )
    for cid in (0, 1):
        for pt in active["X"][active["lbl_km"] == cid]:
            lab.point("km_vs_spec", f"k-Means cluster {cid}", float(pt[0]), float(pt[1]))

    lab.chart(
        "dbscan_out",
        f"DBSCAN on {title_name} + 12 outliers (noise recall = {active['outlier_recall']:.0f}%)",
        "x1",
        "x2",
        kind="scatter",
    )
    for cid in sorted(int(c) for c in np.unique(active["lbl_db_aug"])):
        name = "Noise (-1)" if cid == -1 else f"DBSCAN cluster {cid}"
        for pt in active["X_aug"][active["lbl_db_aug"] == cid]:
            lab.point("dbscan_out", name, float(pt[0]), float(pt[1]))

    lab.metric(f"k-Means ({title_name})", active["acc_km"], "%", "convex Voronoi split")
    lab.metric(f"Ward ({title_name})", active["acc_ward"], "%", "spherical variance linkage")
    lab.metric(f"DBSCAN ({title_name})", active["acc_db"], "%", f"outlier recall = {active['outlier_recall']:.0f}%")
    lab.metric(f"Spectral ({title_name})", active["acc_sp"], "%", "RBF graph Laplacian (gamma=40)")

    _real_data(m, lab)
    lab.answer("km_acc", active["acc_km"])
    lab.answer("spec_acc", active["acc_sp"])

    ok = (
        res_moons["acc_km"] < 82.0
        and res_circles["acc_km"] < 82.0
        and res_moons["acc_db"] > 95.0
        and res_circles["acc_db"] > 95.0
        and res_moons["acc_sp"] > 95.0
        and res_circles["acc_sp"] > 95.0
        and res_moons["outlier_recall"] >= 90.0
        and res_circles["outlier_recall"] >= 90.0
    )
    lab.goal(
        ok,
        f"Moons (kM={res_moons['acc_km']:.1f}%, DB={res_moons['acc_db']:.1f}%, Sp={res_moons['acc_sp']:.1f}%); "
        f"Circles (kM={res_circles['acc_km']:.1f}%, DB={res_circles['acc_db']:.1f}%, Sp={res_circles['acc_sp']:.1f}%); "
        f"DBSCAN outlier recall {min(res_moons['outlier_recall'], res_circles['outlier_recall']):.0f}%.",
    )


# --- real data ---

def _purity(labels, y):
    return 100.0 * sum(int(np.bincount(y[labels == k]).max()) for k in np.unique(labels) if k >= 0) / len(y)


def _km(X, K, seed):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(30):
        D = pairwise_sq_dists(X, C)
        lab = np.argmin(D, axis=1)
        C = np.array([X[lab == k].mean(axis=0) if np.any(lab == k) else C[k] for k in range(K)])
    return float(np.sum(np.min(D, axis=1))), lab


def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_digits(500)
    km = min((np.inf, None), *[_km(X, 10, s) for s in range(5)], key=lambda r: r[0])[1]
    lab.chart("real_digits", "Real data: recovering 10 digit classes from 500 unlabeled images", "method", "cluster purity (%)", kind="bar", ref={"y": 10.0, "label": "chance"})
    out = {"k-Means": _purity(km, y), "Ward": _purity(m.agglomerative_ward(X, 10), y), "Spectral": _purity(m.spectral_cluster(X, 10, gamma=0.1), y)}
    db = m.dbscan_fit(X, 1.4, 5)
    out["DBSCAN"] = _purity(db, y)
    for name, v in out.items():
        lab.bar("real_digits", name, v, "purity")
    lab.metric("Digits: Ward purity", out["Ward"], "%", f"k-Means {out['k-Means']:.0f}%, spectral {out['Spectral']:.0f}%")
    lab.metric("Digits: DBSCAN noise share", 100.0 * float(np.mean(db == -1)), "%", "no single eps fits 64-dimensional data")
