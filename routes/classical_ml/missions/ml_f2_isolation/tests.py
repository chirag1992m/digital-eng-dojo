import math
import numpy as np
from cml_lab.utils import roc_auc_exact


def test_mahalanobis_distance_exact_and_regularized(m):
    """mahalanobis_distance matches analytic ellipsoid scaling and handles singular covariance"""
    mean = np.array([1.0, -2.0])
    cov = np.array([[4.0, 0.0], [0.0, 0.25]])
    X = np.array([[3.0, -2.0], [1.0, -1.5], [1.0, -2.0]])
    d = m.mahalanobis_distance(X, mean, cov)
    # (3-1)/2 = 1.0, (-1.5 - -2)/0.5 = 1.0, 0.0
    assert np.allclose(d, [1.0, 1.0, 0.0], atol=1e-5), f"expected [1, 1, 0], got {d}"
    # Singular covariance must stay finite via regularization
    sing_cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    d_sing = m.mahalanobis_distance(X, mean, sing_cov)
    assert np.all(np.isfinite(d_sing)), "singular covariance produced non-finite Mahalanobis distances"


def test_c_factor_values(m):
    """c_factor matches exact BST harmonic path-length normalization"""
    assert m.c_factor(1) == 0.0
    assert m.c_factor(2) == 1.0
    want_128 = 2.0 * (math.log(127.0) + 0.5772156649) - 2.0 * 127.0 / 128.0
    assert abs(m.c_factor(128) - want_128) < 1e-8, f"c_factor(128): expected {want_128}, got {m.c_factor(128)}"


def test_lof_multi_density_fringe(m):
    """local_outlier_factor assigns ~1.0 to both dense and sparse clusters and >> 2 to a tight-cluster fringe outlier"""
    rng = np.random.default_rng(5)
    tight = rng.normal([-4.0, 0.0], 0.2, size=(120, 2))
    wide = rng.normal([4.0, 0.0], 1.5, size=(120, 2))
    fringe = np.array([[-4.0, 1.4], [-2.6, 0.0], [-5.4, 0.0]])
    X = np.vstack([tight, wide, fringe])
    lof = m.local_outlier_factor(X, k=12)
    assert lof.shape == (len(X),)
    assert 0.85 < float(np.median(lof[:120])) < 1.20, f"tight cluster median LOF should be ~1, got {np.median(lof[:120]):.2f}"
    assert 0.85 < float(np.median(lof[120:240])) < 1.25, f"wide cluster median LOF should be ~1, got {np.median(lof[120:240]):.2f}"
    assert float(np.min(lof[240:])) > 2.5, f"fringe anomalies near tight cluster must score > 2.5, got {lof[240:]}"


def test_isolation_forest_scores_and_auc(m):
    """IsolationForest isolates far anomalies faster (higher scores, shorter paths) with ROC-AUC > 0.96"""
    rng = np.random.default_rng(9)
    normal = rng.normal(0.0, 1.0, size=(240, 3))
    outliers = rng.uniform(-9.0, 9.0, size=(20, 3))
    outliers = outliers / np.maximum(np.linalg.norm(outliers, axis=1, keepdims=True), 1e-6) * 7.5
    X = np.vstack([normal, outliers])
    y = np.concatenate([np.zeros(240, dtype=np.int64), np.ones(20, dtype=np.int64)])

    iso = m.IsolationForest(n_trees=80, max_samples=128, seed=0).fit(X)
    h = iso.average_path_length(X)
    s = iso.score(X)
    assert s.shape == (260,)
    assert np.all((s > 0.0) & (s <= 1.0)), "IsolationForest anomaly scores must lie in (0, 1]"
    assert float(np.mean(h[y == 1])) < float(np.mean(h[y == 0])) - 2.0, "outliers must have much shorter path lengths"
    assert float(np.mean(s[y == 1])) > 0.65, f"expected outlier mean score > 0.65, got {np.mean(s[y == 1]):.3f}"
    auc = roc_auc_exact(y, s)
    assert auc > 0.96, f"expected IsolationForest ROC-AUC > 0.96 on clear outliers, got {auc:.3f}"
