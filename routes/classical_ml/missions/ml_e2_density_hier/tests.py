import numpy as np
from cml_lab.datasets import make_concentric_circles, make_two_moons


def _binary_acc(y_true, y_pred):
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    return max(float(np.mean(y_p == y_t)), float(np.mean(y_p == (1 - y_t))))


def test_dbscan_core_border_and_noise(m):
    """dbscan_fit separates dense blobs, assigns border points, and labels outliers -1"""
    rng = np.random.default_rng(4)
    c0 = rng.normal([0.0, 0.0], 0.15, size=(20, 2))
    c1 = rng.normal([4.0, 0.0], 0.15, size=(20, 2))
    border = np.array([[0.55, 0.0]])  # within eps=0.7 of c0 core points, but fewer than 5 neighbors itself
    outliers = np.array([[10.0, 10.0], [-8.0, 7.0], [2.0, -9.0]])
    X = np.vstack([c0, c1, border, outliers])
    labels = m.dbscan_fit(X, eps=0.7, min_pts=5)
    assert labels.shape == (len(X),)
    assert np.all(labels[-3:] == -1), f"expected all 3 far outliers to be -1, got {labels[-3:]}"
    assert labels[0] >= 0 and labels[20] >= 0 and labels[0] != labels[20], "expected 2 distinct clusters"
    assert np.all(labels[:20] == labels[0]) and np.all(labels[20:40] == labels[20])
    assert labels[40] == labels[0], f"border point should join cluster {labels[0]}, got {labels[40]}"


def test_dbscan_two_moons(m):
    """dbscan_fit traces two interleaving moons cleanly (>95% accuracy)"""
    X, y = make_two_moons(n=200, noise=0.05, seed=0)
    labels = m.dbscan_fit(X, eps=0.22, min_pts=5)
    uniq = sorted(int(c) for c in np.unique(labels) if c >= 0)
    assert len(uniq) == 2, f"expected 2 non-noise clusters on moons, got {uniq}"
    acc = _binary_acc(y, labels)
    assert acc > 0.95, f"expected DBSCAN accuracy > 95% on two moons, got {100 * acc:.1f}%"


def test_ward_exact_variance_linkage(m):
    """agglomerative_ward merges by exact Ward variance increase (distinct from single linkage)"""
    # 4 points at 0.0, 1 point at 1.0, 1 point at 2.1:
    # Single linkage merges 0.0 & 1.0 (dist 1.0 < 1.1).
    # Ward cost: delta({0,0,0,0}, {1.0}) = (4*1/5)*1.0^2 = 0.80 > delta({1.0}, {2.1}) = (1*1/2)*1.1^2 = 0.605!
    X = np.array([[0.0], [0.0], [0.0], [0.0], [1.0], [2.1]])
    labels = m.agglomerative_ward(X, n_clusters=2)
    assert labels.shape == (6,)
    assert len(np.unique(labels)) == 2
    assert len(set(labels[:4])) == 1, "the four coincident points must stay in one cluster"
    assert labels[4] == labels[5] and labels[4] != labels[0], (
        f"Ward must merge {{1.0}} and {{2.1}} (delta=0.605 < 0.80), got labels {labels}"
    )


def test_spectral_moons_and_circles(m):
    """spectral_cluster solves both concentric circles and two moons (>95% accuracy)"""
    Xm, ym = make_two_moons(n=180, noise=0.05, seed=1)
    lm = m.spectral_cluster(Xm, n_clusters=2, gamma=18.0, seed=0)
    acc_m = _binary_acc(ym, lm)
    assert acc_m > 0.95, f"expected Spectral accuracy > 95% on moons, got {100 * acc_m:.1f}%"

    Xc, yc = make_concentric_circles(n=180, noise=0.05, factor=0.45, seed=1)
    lc = m.spectral_cluster(Xc, n_clusters=2, gamma=40.0, seed=0)
    acc_c = _binary_acc(yc, lc)
    assert acc_c > 0.95, f"expected Spectral accuracy > 95% on concentric circles, got {100 * acc_c:.1f}%"
