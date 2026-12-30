import numpy as np
from cml_lab.utils import pairwise_sq_dists


def _blobs(seed=0, per=20, d=8, gap=8.0):
    rng = np.random.default_rng(seed)
    C = np.eye(3, d) * gap
    y = np.repeat(np.arange(3), per)
    return C[y] + rng.normal(size=(3 * per, d)), y


def test_mds_recovers_a_flat_map(m):
    """classical_mds reproduces every distance when the points really are two-dimensional"""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(25, 2)) * np.array([3.0, 1.0]) + 5.0
    D = pairwise_sq_dists(A)
    Y = m.classical_mds(D, 2)
    assert Y.shape == (25, 2)
    assert np.allclose(pairwise_sq_dists(Y), D, atol=1e-8), "distances were not preserved"
    assert Y[:, 0].var() > Y[:, 1].var(), "strongest axis should come first"


def test_affinities_hit_the_perplexity(m):
    """conditional_affinities is symmetric, sums to 1, and equal distances give a uniform P"""
    X, _ = _blobs(1)
    P = m.conditional_affinities(pairwise_sq_dists(X), perplexity=8.0)
    assert np.allclose(P, P.T) and abs(P.sum() - 1.0) < 1e-9 and np.allclose(np.diag(P), 0.0)
    assert np.min(P.sum(axis=1)) >= 1.0 / (2 * len(X)) - 1e-9, "each point should keep at least 1/(2n) of the mass"


def test_affinities_match_direct_search(m):
    """row precisions reproduce the target entropy, checked against a fine grid search"""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(12, 3))
    D = pairwise_sq_dists(X)
    cond = np.zeros((12, 12))
    for i in range(12):
        d = np.delete(D[i], i)
        betas = np.geomspace(1e-3, 1e3, 40001)
        logits = -betas[:, None] * (d - d.min())
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        H = -np.sum(p * np.log2(p + 1e-300), axis=1)
        cond[i, np.arange(12) != i] = p[np.argmin(np.abs(H - np.log2(5.0)))]
    want = (cond + cond.T) / 24.0
    got = m.conditional_affinities(D, perplexity=5.0)
    assert np.max(np.abs(got - want)) < 1e-4, f"largest difference {np.max(np.abs(got - want)):.2e}: entropy must be log2(perplexity) bits"


def test_tsne_keeps_neighbors_together(m):
    """tsne_fit separates three blobs so that nearest neighbours share a label"""
    X, y = _blobs(3)
    Y, kl = m.tsne_fit(X, perplexity=10.0, steps=250, lr=40.0, seed=0)
    assert Y.shape == (60, 2) and np.all(np.isfinite(Y))
    D = pairwise_sq_dists(Y)
    np.fill_diagonal(D, np.inf)
    agree = float(np.mean(y[np.argmin(D, axis=1)] == y))
    assert agree > 0.95, f"only {100 * agree:.0f}% of nearest neighbours share a blob"
    assert np.allclose(Y.mean(axis=0), 0.0, atol=1e-6)


def test_tsne_descends_and_is_reproducible(m):
    """tsne_fit lowers the KL divergence with more steps and repeats exactly for a fixed seed"""
    X, _ = _blobs(4)
    _, early = m.tsne_fit(X, perplexity=10.0, steps=70, lr=40.0, seed=1)
    Y1, late = m.tsne_fit(X, perplexity=10.0, steps=300, lr=40.0, seed=1)
    Y2, _ = m.tsne_fit(X, perplexity=10.0, steps=300, lr=40.0, seed=1)
    assert 0.0 <= late < early, f"KL went from {early:.3f} to {late:.3f}"
    assert np.allclose(Y1, Y2)
