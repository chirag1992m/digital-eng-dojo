import numpy as np


def test_pca_uses_direction_of_spread(m):
    """fit_pca_uncentered finds the direction of variation, not the direction of the mean"""
    rng = np.random.default_rng(0)
    d = np.array([1.0, -1.0]) / np.sqrt(2.0)
    X = np.array([50.0, 50.0]) + rng.normal(0, 3.0, size=(300, 1)) * d + rng.normal(0, 0.2, size=(300, 2))
    R, C = m.fit_pca_uncentered(X, 1)
    cos = abs(float(C[0] @ d))
    assert cos > 0.99, f"component should point along the spread, |cos| = {cos:.2f}"
    err = float(np.mean(np.sum((X - R) ** 2, axis=1)))
    assert err < 0.1, f"reconstruction error {err:.2f}, expected about 0.04"


def test_pca_ignores_a_constant_shift(m):
    """adding a constant to every row must not change the components or the error"""
    X = np.random.default_rng(1).normal(size=(100, 4)) * np.array([3.0, 2.0, 1.0, 0.5])
    R0, C0 = m.fit_pca_uncentered(X, 2)
    R1, C1 = m.fit_pca_uncentered(X + 1000.0, 2)
    assert np.allclose(np.abs(np.sum(C0 * C1, axis=1)), 1.0, atol=1e-6), "components moved when the data was shifted"
    assert np.allclose(R1 - 1000.0, R0, atol=1e-5)


def test_scaled_pca_ignores_units(m):
    """scale_and_pca gives the same answer in millimetres and in metres"""
    rng = np.random.default_rng(2)
    z = rng.normal(size=(300, 1))
    X = np.column_stack([z + 0.3 * rng.normal(size=(300, 1)), z + 0.3 * rng.normal(size=(300, 1)), rng.normal(size=(300, 1))])
    _, a = m.scale_and_pca(X, 2)
    _, b = m.scale_and_pca(X * np.array([1.0, 1.0, 1000.0]), 2)
    assert np.allclose(a, b, atol=1e-6), f"variance shares changed with the units: {a} vs {b}"
    assert 0.5 < b[0] < 0.75, f"first component should hold about 2/3 of the variance, got {b[0]:.2f}"


def test_kmeans_survives_sorted_rows(m):
    """cluster_with_kmeans finds six well-separated groups even when rows arrive sorted by group"""
    for seed in range(3):
        y = np.repeat(np.arange(6), 30)
        X = np.array([[10.0 * k, 0.0] for k in range(6)])[y] + np.random.default_rng(seed).normal(size=(180, 2))
        labels, inertia = m.cluster_with_kmeans(X, 6, seed=0)
        purity = sum(np.bincount(y[labels == k]).max() for k in np.unique(labels)) / 180
        assert purity > 0.98, f"purity {purity:.2f}: some true groups were merged while another was split"
        assert inertia < 500, f"inertia {inertia:.0f}, expected about 350"
