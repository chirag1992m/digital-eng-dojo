import math
import numpy as np


def _make_ring(K=6, per=35, std=0.45, seed=0):
    rng = np.random.default_rng(seed)
    R = 2.0 * K
    angles = np.linspace(0.0, 2.0 * np.pi, K, endpoint=False)
    jitter = np.where(np.arange(K) % 2 == 0, 0.10, -0.10) * (6.0 / K)
    centers = np.column_stack([R * np.cos(angles + jitter), R * np.sin(angles + jitter)])
    xs = [rng.normal(c, std, size=(per, 2)) for c in centers]
    ys = [np.full(per, k, dtype=np.int64) for k in range(K)]
    return np.vstack(xs), np.concatenate(ys), centers


def test_kmeans_pp_spreads_seeds(m):
    """kmeans_pp_init spreads initial centroids across well-separated clusters via D^2 weighting"""
    X, y, centers = _make_ring(K=4, per=30, std=0.3, seed=7)
    hits = 0
    for s in range(12):
        C = m.kmeans_pp_init(X, 4, seed=s)
        assert C.shape == (4, 2), f"expected shape (4, 2), got {C.shape}"
        nearest_true = [int(np.argmin(np.sum((centers - c) ** 2, axis=1))) for c in C]
        if len(set(nearest_true)) == 4:
            hits += 1
    assert hits >= 10, f"expected k-Means++ to cover all 4 separated clusters on >=10/12 seeds, got {hits}/12"


def test_kmeans_fit_consistency_and_recovery(m):
    """kmeans_fit recovers clean clusters with consistent centroids, labels, and exact inertia"""
    X, y, _ = _make_ring(K=3, per=40, std=0.4, seed=3)
    C, labels, inertia = m.kmeans_fit(X, 3, init="kmeans++", seed=0)
    assert C.shape == (3, 2)
    assert labels.shape == (len(X),)
    expected_inertia = float(np.sum((X - C[labels]) ** 2))
    assert abs(inertia - expected_inertia) < 1e-8, f"inertia {inertia:.4f} does not match sum ||x - c||^2 = {expected_inertia:.4f}"
    assert inertia < 65.0, f"inertia {inertia:.2f} too high on 3 clean clusters"


def test_kmeans_empty_cluster_safety(m):
    """kmeans_fit handles empty clusters cleanly without NaN centroids"""
    X = np.vstack([np.zeros((10, 2)), np.full((10, 2), 10.0)])
    C, labels, inertia = m.kmeans_fit(X, 3, init="random", seed=1)
    assert np.all(np.isfinite(C)), "centroids contain non-finite values when a cluster empties"
    assert math.isfinite(inertia) and inertia >= 0.0


def test_kmeans_pp_beats_random_seeding(m):
    """kmeans++ achieves dramatically lower mean inertia than uniform random init on 6 clusters"""
    X, _, _ = _make_ring(K=6, per=35, std=0.45, seed=0)
    pp_in = [m.kmeans_fit(X, 6, init="kmeans++", seed=s)[2] for s in range(20)]
    rd_in = [m.kmeans_fit(X, 6, init="random", seed=s)[2] for s in range(20)]
    assert np.mean(pp_in) < 0.55 * np.mean(rd_in), (
        f"expected k-Means++ mean inertia ({np.mean(pp_in):.1f}) << random ({np.mean(rd_in):.1f})"
    )


def test_silhouette_exact_and_edge_cases(m):
    """silhouette_score matches exact hand-calculated Rousseeuw formula and handles edge cases"""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
    labels = np.array([0, 0, 1, 1])
    got = m.silhouette_score(X, labels)
    b = 0.5 * (10.0 + math.sqrt(101.0))
    want = (b - 1.0) / b
    assert abs(got - want) < 1e-10, f"expected exact silhouette {want:.8f}, got {got:.8f}"

    bad_labels = np.array([0, 1, 0, 1])
    assert m.silhouette_score(X, bad_labels) < 0.0, "swapped labels must yield negative silhouette"
    assert m.silhouette_score(X, np.zeros(4, dtype=np.int64)) == 0.0, "single cluster must return 0.0"

    # Singleton cluster check: point 4 is alone -> contributes 0.0
    X5 = np.vstack([X, [[50.0, 50.0]]])
    l5 = np.array([0, 0, 1, 1, 2])
    s5 = m.silhouette_score(X5, l5)
    want5 = 4.0 * want / 5.0
    assert abs(s5 - want5) < 1e-10, f"singleton cluster must contribute 0.0: expected {want5:.6f}, got {s5:.6f}"
