import numpy as np
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy, train_test_split


def test_pairwise_distance_metrics(m):
    """pairwise_distance computes exact Euclidean, Manhattan, and Cosine distances"""
    A = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
    B = np.array([[3.0, 4.0], [0.0, 1.0]])
    de = m.pairwise_distance(A, B, metric="euclidean")
    assert de.shape == (3, 2)
    assert np.allclose(de, [[5.0, 1.0], [0.0, np.sqrt(18.0)], [np.sqrt(20.0), np.sqrt(2.0)]], atol=1e-10)
    dm = m.pairwise_distance(A, B, metric="manhattan")
    assert np.allclose(dm, [[7.0, 1.0], [0.0, 6.0], [6.0, 2.0]], atol=1e-10)
    U = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 5.0], [-3.0, 0.0]])
    dc = m.pairwise_distance(U, U, metric="cosine")
    assert abs(dc[0, 1]) < 1e-10, "parallel vectors must have cosine distance 0"
    assert abs(dc[0, 2] - 1.0) < 1e-10, "orthogonal vectors must have cosine distance 1"
    assert abs(dc[0, 3] - 2.0) < 1e-10, "opposite vectors must have cosine distance 2"


def test_knn_uniform_vs_distance_weights(m):
    """distance weighting lets a very close neighbor beat two far neighbors and handles exact zero distance"""
    X_tr = np.array([[0.1, 0.0], [2.0, 0.0], [2.5, 0.0], [0.0, 5.0]])
    y_tr = np.array([1, 0, 0, 0])
    X_q = np.array([[0.0, 0.0], [0.1, 0.0]])
    p_uni = m.knn_predict(X_tr, y_tr, X_q, k=3, weights="uniform")
    p_dst = m.knn_predict(X_tr, y_tr, X_q, k=3, weights="distance")
    assert p_uni[0] == 0, f"uniform 3-NN should pick majority class 0, got {p_uni[0]}"
    assert p_dst[0] == 1, f"distance-weighted 3-NN should pick close class 1, got {p_dst[0]}"
    assert p_dst[1] == 1, f"exact match at distance 0 must return class 1, got {p_dst[1]}"


def test_knn_multiclass_and_cosine(m):
    """knn_predict handles multiclass labels and cosine distance on directional clusters"""
    X_tr = np.array([
        [1.0, 0.1], [10.0, 0.5],
        [0.1, 1.0], [0.5, 10.0],
        [-1.0, -0.1], [-10.0, -0.4],
    ])
    y_tr = np.array([0, 0, 1, 1, 2, 2])
    X_te = np.array([[50.0, 2.0], [2.0, 50.0], [-40.0, -1.0]])
    preds = m.knn_predict(X_tr, y_tr, X_te, k=2, weights="uniform", metric="cosine")
    assert np.array_equal(preds, np.array([0, 1, 2])), f"cosine k-NN expected [0, 1, 2], got {preds}"


def test_distance_concentration_grows_with_dim(m):
    """distance_concentration climbs steeply from low dimension (d=2) to high dimension (d=100)"""
    rng = np.random.default_rng(42)
    c2 = m.distance_concentration(rng.uniform(0.0, 1.0, size=(120, 2)))
    c100 = m.distance_concentration(rng.uniform(0.0, 1.0, size=(120, 100)))
    assert 0.0 < c2 < 0.20, f"expected low concentration in 2D (<0.20), got {c2:.3f}"
    assert 0.60 < c100 <= 1.0, f"expected high concentration in 100D (>0.60), got {c100:.3f}"


def test_knn_accuracy_on_moons(m):
    """5-NN achieves > 90% accuracy on clean two-moons classification"""
    X, y = make_two_moons(n=240, noise=0.14, seed=5)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=5)
    preds = m.knn_predict(X_tr, y_tr, X_te, k=5, weights="distance")
    acc = accuracy(y_te, preds)
    assert acc > 0.90, f"expected > 90% accuracy on two moons, got {100 * acc:.1f}%"
