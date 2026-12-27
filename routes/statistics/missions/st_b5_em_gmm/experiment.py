import itertools
import numpy as np
from stat_lab.real import load_seeds


def _make_slanted_clusters(K_true, n_per=160, seed=1977):
    """Generate K_true parallel slanted 2-D elliptical clusters where isotropic k-means fails."""
    rng = np.random.default_rng(seed)
    angle = np.pi / 4.0
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    cov = R @ np.diag([1.75 ** 2, 0.28 ** 2]) @ R.T
    perp = np.array([-np.sin(angle), np.cos(angle)])
    offsets = (np.arange(K_true) - 0.5 * (K_true - 1)) * 1.35

    xs, ys = [], []
    for k, off in enumerate(offsets):
        mean = off * perp
        xs.append(rng.multivariate_normal(mean, cov, size=n_per))
        ys.append(np.full(n_per, k, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


def _best_cluster_accuracy(y_true, y_pred, K):
    best = 0.0
    for perm in itertools.permutations(range(K)):
        mapped = np.array([perm[c] for c in y_pred])
        acc = float(np.mean(mapped == y_true))
        if acc > best:
            best = acc
    return 100.0 * best


def _fit_kmeans(X, K, n_init=8, max_iter=40, seed=1977):
    rng = np.random.default_rng(seed)
    n = len(X)
    best_inertia = float("inf")
    best_labels = None
    for _ in range(n_init):
        centers = X[rng.choice(n, size=K, replace=False)].copy()
        for _ in range(max_iter):
            d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(d2, axis=1)
            new_centers = np.array([
                X[labels == k].mean(axis=0) if np.any(labels == k) else centers[k]
                for k in range(K)
            ])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
    return best_labels


def run(m, lab, K_true=3):
    X, y_true = _make_slanted_clusters(K_true, n_per=160, seed=1977)
    n, d = X.shape

    lab.chart("ll", f"EM log-likelihood monotonicity (K = {K_true})", "EM iteration", "log-likelihood")
    lab.chart("bic", f"BIC model selection across K = 1..6 (true K = {K_true})", "number of components K", "BIC (lower is better)")
    lab.chart("acc", f"Cluster recovery on {K_true} parallel slanted ellipses", "method", "accuracy (%)", kind="bar")

    ks = [1, 2, 3, 4, 5, 6]
    bics = {}
    best_fits = {}
    for idx, K in enumerate(ks):
        lab.status(f"Fitting GMM with K={K} components (restarts)", (idx + 0.5) / len(ks))
        restarts = 1 if K == 1 else 12
        best_fit = None
        for r in range(restarts):
            fit = m.fit_gmm(X, K, max_iter=80, tol=1e-5, seed=100 * K + r)
            if best_fit is None or fit["log_lik"] > best_fit["log_lik"]:
                best_fit = fit
        best_fits[K] = best_fit
        bic_val = float(m.gmm_bic(best_fit["log_lik"], n, K, d))
        bics[K] = bic_val
        lab.point("bic", "GMM BIC", K, bic_val)

    true_fit = best_fits[K_true]
    for it, ll in enumerate(true_fit["history"]):
        lab.point("ll", f"EM (K={K_true})", it, float(ll))

    gmm_pred = np.argmax(true_fit["gamma"], axis=1)
    km_pred = _fit_kmeans(X, K_true, n_init=8, seed=1977)
    gmm_acc = _best_cluster_accuracy(y_true, gmm_pred, K_true)
    km_acc = _best_cluster_accuracy(y_true, km_pred, K_true)

    lab.bar("acc", "Full-covariance GMM (EM)", gmm_acc, "Accuracy")
    lab.bar("acc", "Isotropic k-means", km_acc, "Accuracy")

    bic_best_k = min(bics, key=bics.get)
    hist = true_fit["history"]
    monotonic = all(hist[i] >= hist[i - 1] - 1e-5 for i in range(1, len(hist)))

    lab.metric("BIC-selected K", bic_best_k, "clusters", f"true K = {K_true}, BIC = {bics[bic_best_k]:.1f}")
    lab.metric("GMM recovery accuracy", gmm_acc, "%", f"vs isotropic k-means {km_acc:.1f}%")
    lab.metric("EM iterations", len(hist) - 1, "steps", "monotonic climb" if monotonic else "non-monotonic!")

    _real_data(m, lab)
    lab.answer("bic_k", bic_best_k)
    lab.answer("gmm_acc", round(gmm_acc, 1))
    ok = (bic_best_k == K_true) and monotonic and (gmm_acc >= km_acc + 15.0)
    lab.goal(ok, f"BIC chose K={bic_best_k} (true {K_true}); GMM got {gmm_acc:.1f}% vs k-means {km_acc:.1f}%.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, variety = load_seeds()
    Z = X[:, [0, 6]]
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    lab.chart("real_seeds", "Real data: how many wheat varieties? (210 kernels, area and groove length, labels hidden)", "number of components K", "BIC (lower is better)")
    bic, fits = {}, {}
    for K in (1, 2, 3, 4, 5, 6):
        runs = [m.fit_gmm(Z, K, seed=s) for s in range(4)]
        fits[K] = max(runs, key=lambda r: r["log_lik"])
        bic[K] = m.gmm_bic(fits[K]["log_lik"], len(Z), K, 2)
        lab.point("real_seeds", "BIC", K, bic[K])
    label = np.argmax(fits[3]["gamma"], axis=1)
    pure = 100.0 * sum(int(np.bincount(variety[label == k]).max()) for k in np.unique(label)) / len(label)
    lab.metric("Wheat: K chosen by BIC", min(bic, key=bic.get), "", f"3 true varieties; the 3-component fit matches them for {pure:.0f}% of kernels")
