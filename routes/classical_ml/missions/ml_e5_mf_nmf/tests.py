import numpy as np


def test_nmf_stays_nonnegative_and_descends(m):
    """nmf_fit keeps W and H non-negative while the error never goes up"""
    V = np.random.default_rng(0).uniform(0.0, 1.0, size=(30, 20))
    W, H, err = m.nmf_fit(V, 4, steps=80)
    assert W.shape == (30, 4) and H.shape == (4, 20) and len(err) == 80
    assert W.min() >= 0.0 and H.min() >= 0.0, "a factor went negative"
    assert np.all(np.diff(err) <= 1e-9), f"error increased by {np.max(np.diff(err)):.2e}"
    assert abs(err[-1] - np.linalg.norm(V - W @ H)) < 1e-9, "errors must hold the Frobenius norm after each step"


def test_nmf_recovers_low_rank_data(m):
    """nmf_fit nearly reproduces a matrix that really is a product of non-negative factors"""
    rng = np.random.default_rng(1)
    V = rng.uniform(size=(40, 3)) @ rng.uniform(size=(3, 25))
    W, H, _ = m.nmf_fit(V, 3, steps=600)
    rel = float(np.linalg.norm(V - W @ H) / np.linalg.norm(V))
    assert rel < 0.02, f"relative error {rel:.3f}, expected below 0.02"


def _planted(seed=0, nu=60, ni=40, k=2):
    rng = np.random.default_rng(seed)
    full = 3.0 + rng.normal(0, 0.5, nu)[:, None] + rng.normal(0, 0.5, ni)[None, :] + rng.normal(size=(nu, k)) @ rng.normal(size=(k, ni))
    mask = rng.random((nu, ni)) < 0.5
    u, i = np.where(mask)
    return full, mask, (u, i, full[u, i])


def test_mf_fills_in_missing_ratings(m):
    """biased_mf_als predicts held-out entries of a planted low-rank matrix"""
    full, mask, obs = _planted()
    mu, bu, bi, P, Q = m.biased_mf_als(obs, 60, 40, rank=2, reg=0.1, steps=25)
    assert P.shape == (60, 2) and Q.shape == (40, 2)
    pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
    err = float(np.sqrt(np.mean((pred - full)[~mask] ** 2)))
    assert err < 0.2, f"held-out RMSE {err:.3f} on noiseless rank-2 data, expected below 0.2"


def test_mf_biases_are_ridge_solutions(m):
    """with rank 0 the item bias is a shrunken mean of what the user biases leave over"""
    u, i, r = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), np.array([5.0, 5.0, 1.0, 1.0])
    mu, bu, bi, P, Q = m.biased_mf_als((u, i, r), 2, 2, rank=0, reg=2.0, steps=30)
    assert mu == 3.0
    assert np.allclose(bu, 0.0, atol=1e-9), f"both users average 3, got {bu}"
    assert np.allclose(bi, [1.0, -1.0], atol=1e-9), f"expected sum / (count + reg) = 4 / 4 = 1, got {bi}"


def test_mf_unseen_rows_stay_neutral(m):
    """a user and an item with no ratings fall back to the global mean"""
    _, _, (u, i, r) = _planted(2)
    mu, bu, bi, P, Q = m.biased_mf_als((u, i, r), 61, 41, rank=2, reg=0.5, steps=5)
    assert abs(bu[60] + bi[40] + P[60] @ Q[40]) < 1e-12, "no data means no adjustment"
