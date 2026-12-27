import numpy as np


def test_poly_features_columns(m):
    """poly_features returns [x, x^2, ..., x^d] with no constant column"""
    Z = m.poly_features([2.0, -1.0, 0.5], 4)
    assert Z.shape == (3, 4), f"expected shape (3, 4), got {Z.shape}"
    want = np.array([[2, 4, 8, 16], [-1, 1, -1, 1], [0.5, 0.25, 0.125, 0.0625]], dtype=np.float64)
    assert np.allclose(Z, want), f"got {Z}"


def test_spline_basis_is_smooth_and_local(m):
    """cubic_spline_basis has hinge columns that vanish left of each knot and stay C2 smooth across it"""
    knots = np.array([-0.5, 0.3])
    x = np.linspace(-1.0, 1.0, 9)
    Z = m.cubic_spline_basis(x, knots)
    assert Z.shape == (9, 5), f"expected 3 + 2 = 5 columns, got {Z.shape}"
    assert np.allclose(Z[:, :3], np.column_stack([x, x**2, x**3]))
    assert np.all(Z[x <= -0.5, 3] == 0.0) and np.all(Z[x <= 0.3, 4] == 0.0), "hinge must be 0 left of its knot"
    assert abs(Z[-1, 3] - 1.5**3) < 1e-12 and abs(Z[-1, 4] - 0.7**3) < 1e-12
    h = 1e-3
    trio = m.cubic_spline_basis([0.3 - h, 0.3, 0.3 + h], knots)[:, 4]
    second = (trio[0] - 2 * trio[1] + trio[2]) / h**2
    assert abs(second) < 0.02, f"second derivative must be continuous (about 0) at the knot, got {second:.3f}"


def test_rbf_features_peak_and_decay(m):
    """rbf_features peaks at 1 on its center and decays by exp(-gamma d^2)"""
    Z = m.rbf_features([0.0, 1.0, 3.0], centers=[0.0, 3.0], gamma=0.5)
    assert Z.shape == (3, 2)
    want = np.exp(-0.5 * np.array([[0.0, 9.0], [1.0, 4.0], [9.0, 0.0]]))
    assert np.allclose(Z, want), f"got {Z}"


def test_feature_cross_one_hot_layout(m):
    """binned_feature_cross puts each row in exactly one cell, at column i * n_bins + j"""
    X = np.array([[0.1, 0.9], [0.4, 0.1], [0.6, 0.6], [0.9, 0.4]])
    e = np.array([0.5])
    Z, _ = m.binned_feature_cross(X, n_bins=2, edges=(e, e))
    want = np.zeros((4, 4))
    want[[0, 1, 2, 3], [1, 0, 3, 2]] = 1.0
    assert np.array_equal(Z, want), f"got\n{Z}"
    rng = np.random.default_rng(0)
    Z5, edges = m.binned_feature_cross(rng.normal(size=(500, 2)), n_bins=5)
    assert Z5.shape == (500, 25) and np.all(Z5.sum(axis=1) == 1.0)
    assert len(edges[0]) == 4 and len(edges[1]) == 4
    row_mass = Z5.reshape(500, 5, 5).sum(axis=(0, 2))
    assert np.all(np.abs(row_mass - 100) <= 1), f"quantile bins should hold ~100 rows each, got {row_mass}"


def test_feature_cross_reuses_training_edges(m):
    """binned_feature_cross encodes shifted test rows with the TRAINING edges, not their own quantiles"""
    rng = np.random.default_rng(1)
    X_tr = rng.uniform(0.0, 1.0, size=(400, 2))
    _, edges = m.binned_feature_cross(X_tr, n_bins=4)
    Z_te, e2 = m.binned_feature_cross(np.full((3, 2), 50.0), n_bins=4, edges=edges)
    assert np.all(Z_te[:, 15] == 1.0), "values above every training edge belong in the last cell"
    assert np.allclose(e2[0], edges[0]) and np.allclose(e2[1], edges[1])
