import pathlib
import numpy as np
from cml_lab.real import load_digits, load_wine
from engine.harness import load_module

CAUSE = "fit_pca_uncentered runs the SVD without subtracting the mean, so the first component points at the average row instead of along the variation"


def _purity(labels, y):
    return 100.0 * sum(int(np.bincount(y[labels == k]).max()) for k in np.unique(labels)) / len(y)


def _sorted_digits():
    """Real digit images in the order a labelled archive would store them: all zeros, then all ones, and so on."""
    X, y = load_digits(500)
    o = np.argsort(y, kind="stable")
    return X[o], y[o]


def run(m, lab):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_e6")
    mods = (("this code", m), ("healthy pipeline", good))

    lab.status("Compressing digit images", 0.15)
    X, y = _sorted_digits()
    total = float(np.sum((X - X.mean(axis=0)) ** 2))
    lab.chart("pca", "Real data: 500 digit images rebuilt from k components", "components k", "variance missed (%)",
              ref={"y": 100.0, "label": "show the average image every time"})
    miss, tilt = {}, {}
    mean_dir = X.mean(axis=0) / np.linalg.norm(X.mean(axis=0))
    for k in (1, 2, 3, 4, 6, 8):
        for name, mod in mods:
            R, C = mod.fit_pca_uncentered(X, k)
            miss[name, k] = 100.0 * float(np.sum((X - R) ** 2)) / total
            lab.point("pca", name, k, miss[name, k])
            if k == 1:
                tilt[name] = abs(float(C[0] @ mean_dir))

    lab.status("Projecting wine chemistry", 0.45)
    W, _, white = load_wine(1500)
    lab.chart("wine", "Real data: do red and white wines separate on the first two components?", "component 1", "component 2", kind="scatter")
    share, sep = {}, {}
    for name, mod in mods:
        Z, s = mod.scale_and_pca(W, 2)
        share[name] = 100.0 * float(s[0])
        Zs = (Z - Z.mean(axis=0)) / Z.std(axis=0)
        D = np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=2)
        np.fill_diagonal(D, np.inf)
        sep[name] = 100.0 * float(np.mean(white[np.argmin(D, axis=1)] == white))
        for p, w in zip(Zs[:120], white[:120]):
            lab.point("wine", f"{name}: {'white' if w else 'red'}", float(p[0]), float(p[1]))

    lab.status("Clustering digits", 0.75)
    lab.chart("km", "Real data: k-Means with K = 10 on digits stored in label order", "pipeline", "cluster purity (%)", kind="bar")
    pure, inert = {}, {}
    for name, mod in mods:
        labels, inertia = mod.cluster_with_kmeans(X, 10, seed=0)
        pure[name], inert[name] = _purity(labels, y), inertia
        lab.bar("km", name, pure[name], "purity")

    a, g = "this code", "healthy pipeline"
    lab.metric("Variance missed by 1 component (this code)", miss[a, 1], "%", f"healthy = {miss[g, 1]:.1f}%")
    lab.metric("Component 1 vs average image (this code)", tilt[a], "|cos|", f"healthy = {tilt[g]:.2f}")
    lab.metric("Wine variance on component 1 (this code)", share[a], "%", f"healthy = {share[g]:.1f}%; nearest neighbour has the same colour {sep[a]:.1f}% vs {sep[g]:.1f}%")
    lab.metric("Digit cluster purity (this code)", pure[a], "%", f"healthy = {pure[g]:.1f}%; inertia {inert[a]:.0f} vs {inert[g]:.0f}")
    lab.answer("cause", CAUSE)
