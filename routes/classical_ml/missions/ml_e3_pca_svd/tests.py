import numpy as np


def _data(seed=0, n=200, d=6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + np.arange(d) * 10.0


def test_pca_matches_covariance_eigenvalues(m):
    """pca_fit returns orthonormal components whose variances are the top covariance eigenvalues"""
    X = _data()
    mean, C, var, ratio = m.pca_fit(X, 3)
    assert C.shape == (3, 6), f"components should be (3, 6), got {C.shape}"
    assert np.allclose(mean, X.mean(axis=0))
    assert np.allclose(C @ C.T, np.eye(3), atol=1e-10), "component rows must be orthonormal"
    eig = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    assert np.allclose(var, eig[:3]), f"expected variances {eig[:3]}, got {var}"
    assert np.allclose(ratio, eig[:3] / eig.sum()), "ratio is relative to TOTAL variance, not just the kept part"


def test_pca_sign_is_deterministic(m):
    """pca_fit makes the largest-magnitude entry of each component positive"""
    _, C, _, _ = m.pca_fit(_data(3), 6)
    top = C[np.arange(6), np.argmax(np.abs(C), axis=1)]
    assert np.all(top > 0), f"largest entries should be positive, got {top}"


def test_transform_round_trip(m):
    """all components reconstruct exactly, and scores are centered and uncorrelated"""
    X = _data(1)
    mean, C, var, _ = m.pca_fit(X, 6)
    Z = m.pca_transform(X, mean, C)
    assert np.allclose(m.pca_inverse_transform(Z, mean, C), X), "keeping every component must be lossless"
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(np.cov(Z.T), np.diag(var), atol=1e-8)


def test_eckart_young_tail(m):
    """squared reconstruction error equals the sum of the discarded eigenvalues"""
    X = _data(2)
    mean, C, _, _ = m.pca_fit(X, 2)
    err = np.sum((X - m.pca_inverse_transform(m.pca_transform(X, mean, C), mean, C)) ** 2) / (len(X) - 1)
    tail = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[:4].sum()
    assert abs(err - tail) < 1e-8 * max(1.0, tail), f"error {err:.4f} vs discarded variance {tail:.4f}"


def test_zca_whitens_and_stays_aligned(m):
    """zca_whiten gives identity covariance and keeps each output closest to its own input column"""
    rng = np.random.default_rng(4)
    shared = rng.normal(size=(500, 1))
    X = shared + 0.4 * rng.normal(size=(500, 4)) + 3.0
    Y = m.zca_whiten(X, eps=1e-9)
    assert Y.shape == X.shape
    assert np.allclose(np.cov(Y.T), np.eye(4), atol=1e-5), "covariance should be the identity"
    cross = np.corrcoef(X.T, Y.T)[:4, 4:]
    assert np.all(np.argmax(cross, axis=0) == np.arange(4)), "each whitened column should match its own original column best"
    assert np.min(np.diag(cross)) > 0.5, f"alignment too weak: {np.diag(cross)}"
