import itertools
import numpy as np
from cml_lab.real import load_digits
from cml_lab.datasets import make_anisotropic_clusters


def _make_uneven_ring(K_true, per=40, std=0.5, seed=0):
    rng = np.random.default_rng(seed)
    R = 2.0 * K_true
    angles = np.linspace(0.0, 2.0 * np.pi, K_true, endpoint=False)
    jitter = np.where(np.arange(K_true) % 2 == 0, 0.10, -0.10) * (6.0 / K_true)
    centers = np.column_stack([R * np.cos(angles + jitter), R * np.sin(angles + jitter)])
    xs = [rng.normal(c, std, size=(per, 2)) for c in centers]
    ys = [np.full(per, k, dtype=np.int64) for k in range(K_true)]
    X = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], centers


def _clustering_accuracy(y_true, y_pred, K):
    best = 0.0
    for perm in itertools.permutations(range(K)):
        mapped = np.array([perm[int(p)] if 0 <= int(p) < K else -1 for p in y_pred])
        acc = float(np.mean(mapped == y_true))
        if acc > best:
            best = acc
    return best


def _eval_ring(m, K_true, n_restarts=25):
    X, y, centers = _make_uneven_ring(K_true, per=40, std=0.5, seed=0)
    opt_inertia = float(np.sum((X - centers[y]) ** 2))
    rand_inertias, pp_inertias = [], []
    for s in range(n_restarts):
        _, _, in_r = m.kmeans_fit(X, K_true, init="random", seed=s)
        _, _, in_p = m.kmeans_fit(X, K_true, init="kmeans++", seed=s)
        rand_inertias.append(in_r)
        pp_inertias.append(in_p)

    thresh = 1.5 * opt_inertia
    rand_trap = 100.0 * float(np.mean(np.array(rand_inertias) > thresh))
    pp_trap = 100.0 * float(np.mean(np.array(pp_inertias) > thresh))

    ks = list(range(2, 9))
    sweep_inertia, sweep_sil = [], []
    for K in ks:
        best_in = np.inf
        best_lbl = None
        for s in range(5):
            _, lbl, inert = m.kmeans_fit(X, K, init="kmeans++", seed=100 * K + s)
            if inert < best_in:
                best_in = inert
                best_lbl = lbl
        sweep_inertia.append(best_in)
        sweep_sil.append(float(m.silhouette_score(X, best_lbl)))

    return X, y, opt_inertia, rand_inertias, pp_inertias, rand_trap, pp_trap, ks, sweep_inertia, sweep_sil


def run(m, lab, K_true=6):
    K_true = int(K_true)
    lab.status(f"Running 25 restarts: uniform random vs k-Means++ (K={K_true})", 0.25)
    (
        X, y, opt_inertia, rand_inertias, pp_inertias,
        rand_trap, pp_trap, ks, sweep_inertia, sweep_sil,
    ) = _eval_ring(m, K_true, n_restarts=25)

    lab.chart(
        "restarts",
        f"Inertia across 25 random restarts on {K_true} unevenly spaced clusters",
        "restart index (sorted by inertia)",
        "inertia (sum of squared distances)",
        ref={"y": opt_inertia, "label": "true optimal inertia"},
    )
    for i, (vr, vp) in enumerate(zip(sorted(rand_inertias), sorted(pp_inertias)), start=1):
        lab.point("restarts", "uniform random init", i, vr)
        lab.point("restarts", "k-Means++ init", i, vp)

    lab.status("Sweeping K = 2..8 for Elbow & Silhouette curves", 0.60)
    lab.chart(
        "elbow",
        f"Elbow curve: k-Means inertia vs K (true K = {K_true})",
        "number of clusters K",
        "best inertia (5 restarts)",
    )
    lab.chart(
        "silhouette",
        f"Silhouette score vs K (peaks at true K = {K_true})",
        "number of clusters K",
        "mean Silhouette score",
    )
    for K, inert, sil in zip(ks, sweep_inertia, sweep_sil):
        lab.point("elbow", "k-Means++ inertia", K, inert)
        lab.point("silhouette", "Silhouette score", K, sil)

    lab.status("Testing k-Means on elongated anisotropic ellipses", 0.85)
    X_aniso, y_aniso = make_anisotropic_clusters(n=360, seed=0)
    best_in_a, best_lbl_a = np.inf, None
    for s in range(5):
        _, lbl_a, in_a = m.kmeans_fit(X_aniso, 3, init="kmeans++", seed=s)
        if in_a < best_in_a:
            best_in_a = in_a
            best_lbl_a = lbl_a
    aniso_acc = 100.0 * _clustering_accuracy(y_aniso, best_lbl_a, 3)

    # Compare spherical 3-cluster accuracy for contrast
    X_sph, y_sph, _ = _make_uneven_ring(3, per=100, std=0.5, seed=1)
    _, lbl_sph, _ = m.kmeans_fit(X_sph, 3, init="kmeans++", seed=0)
    sph_acc = 100.0 * _clustering_accuracy(y_sph, lbl_sph, 3)

    lab.chart(
        "aniso_scatter",
        f"k-Means Voronoi failure on slanted ellipses (accuracy = {aniso_acc:.1f}%)",
        "x1",
        "x2",
        kind="scatter",
    )
    for k in range(3):
        pts = X_aniso[best_lbl_a == k]
        for pt in pts[::2]:
            lab.point("aniso_scatter", f"k-Means cluster {k}", float(pt[0]), float(pt[1]))

    lab.chart(
        "geom_bar",
        "Spherical vs anisotropic clusters: k-Means++ accuracy",
        "geometry",
        "clustering accuracy (%)",
        kind="bar",
    )
    lab.bar("geom_bar", "Spherical blobs", sph_acc, "k-Means++")
    lab.bar("geom_bar", "Slanted ellipses", aniso_acc, "k-Means++")

    best_k = ks[int(np.argmax(sweep_sil))]
    sil_at_true = sweep_sil[ks.index(K_true)]

    lab.metric("Random init trap rate", rand_trap, "%", f"inertia > 1.5x optimal ({opt_inertia:.0f})")
    lab.metric("k-Means++ trap rate", pp_trap, "%", f"mean inertia {np.mean(pp_inertias):.0f} vs {np.mean(rand_inertias):.0f}")
    lab.metric(f"Silhouette at K={K_true}", sil_at_true, "", f"argmax K = {best_k}")
    lab.metric("Anisotropic ellipses acc", aniso_acc, "%", "spherical Voronoi cuts chop ellipse tips")

    _real_data(m, lab)
    lab.answer("rand_trap", rand_trap)
    lab.answer("sil_peak", sil_at_true)

    if K_true == 6:
        b_rand_trap, b_pp_trap = rand_trap, pp_trap
        b_rand_mean, b_pp_mean = float(np.mean(rand_inertias)), float(np.mean(pp_inertias))
        b_best_k, b_sil6 = best_k, sil_at_true
    else:
        _, _, _, r_in6, p_in6, b_rand_trap, b_pp_trap, ks6, _, sils6 = _eval_ring(m, 6, n_restarts=25)
        b_rand_mean, b_pp_mean = float(np.mean(r_in6)), float(np.mean(p_in6))
        b_best_k = ks6[int(np.argmax(sils6))]
        b_sil6 = sils6[ks6.index(6)]

    ok = (
        b_pp_trap < b_rand_trap
        and b_pp_mean < 0.6 * b_rand_mean
        and b_best_k == 6
        and b_sil6 > 0.80
    )
    lab.goal(
        ok,
        f"At K=6: k-Means++ trap {b_pp_trap:.0f}% vs random {b_rand_trap:.0f}%, mean inertia {b_pp_mean:.0f} vs {b_rand_mean:.0f}, Silhouette peak at K={b_best_k} ({b_sil6:.3f}).",
    )


# --- real data ---

def _purity(labels, y):
    return 100.0 * sum(int(np.bincount(y[labels == k]).max()) for k in np.unique(labels) if k >= 0) / len(y)


def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_digits(500)
    lab.chart("real_digits", "Real data: k-Means on 500 handwritten digits, labels hidden", "number of clusters K", "Silhouette score")
    sil = {}
    for K in (2, 4, 6, 8, 10, 12, 14):
        runs = [m.kmeans_fit(X, K, init="kmeans++", seed=s) for s in range(3)]
        labels = min(runs, key=lambda r: r[2])[1]
        sil[K] = float(m.silhouette_score(X, labels))
        lab.point("real_digits", "k-Means++", K, sil[K])
        if K == 10:
            pure = _purity(labels, y)
    lab.metric("Digits: cluster purity at K = 10", pure, "%", f"Silhouette is only {sil[10]:.2f}: real clusters touch")
