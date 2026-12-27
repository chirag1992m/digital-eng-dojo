import math
import numpy as np


def test_kde_integrates_to_one(m):
    """All three kernels integrate to 1 and are non-negative"""
    samples = np.array([-1.2, 0.0, 0.5, 2.1], dtype=np.float64)
    grid = np.linspace(-8.0, 10.0, 3601)
    dx = grid[1] - grid[0]
    for kernel in ("gaussian", "epanechnikov", "uniform"):
        dens = m.kde_eval(grid, samples, bandwidth=0.8, kernel=kernel)
        assert dens.shape == grid.shape
        assert np.all(dens >= 0.0), f"{kernel} KDE produced negative density"
        area = float(np.sum(dens) * dx)
        assert abs(area - 1.0) < 5e-3, f"{kernel} KDE integral is {area:.5f}, expected 1.0"


def test_kde_exact_single_point(m):
    """Single-sample KDE equals K((x - x0) / h) / h"""
    grid = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    h = 1.0
    g_val = m.kde_eval(grid, np.array([0.0]), h, "gaussian")
    want_g = np.exp(-0.5 * grid ** 2) / math.sqrt(2.0 * math.pi)
    assert np.allclose(g_val, want_g, atol=1e-12)

    e_val = m.kde_eval(grid, np.array([0.0]), h, "epanechnikov")
    assert abs(e_val[1] - 0.75) < 1e-12 and abs(e_val[2] - 0.75 * 0.75) < 1e-12 and e_val[4] == 0.0

    u_val = m.kde_eval(grid, np.array([0.0]), h, "uniform")
    assert abs(u_val[1] - 0.5) < 1e-12 and u_val[4] == 0.0


def test_silverman_bandwidth(m):
    """silverman_bandwidth matches 0.9 * min(std, IQR/1.34) * n^(-1/5)"""
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 2.0, size=100)
    got = m.silverman_bandwidth(x)
    std = float(np.std(x, ddof=1))
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
    want = 0.9 * min(std, iqr / 1.34) * (100 ** (-0.2))
    assert abs(got - want) < 1e-12, f"got {got:.6f}, expected {want:.6f}"


def test_cv_excludes_self(m):
    """cv_bandwidth excludes self-contribution and does not collapse to the smallest h"""
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, size=120)
    cands = np.array([0.01, 0.05, 0.2, 0.4, 0.8, 1.5])
    best_h, scores = m.cv_bandwidth(x, cands)
    assert scores.shape == cands.shape
    assert best_h >= 0.15, (
        f"CV picked tiny h={best_h}; check that point i is excluded from p_{{-i}}(x_i) (zero the diagonal!)"
    )
    assert scores[0] < scores[3], "tiny h=0.01 must score worse than h=0.4 once self-inclusion is removed"


def test_cv_beats_silverman_on_bimodal(m):
    """LOO-CV chooses a much tighter bandwidth than Silverman on a sharp bimodal mixture"""
    rng = np.random.default_rng(21)
    x = np.concatenate([rng.normal(-2.5, 0.35, 120), rng.normal(2.5, 0.35, 120)])
    h_silv = m.silverman_bandwidth(x)
    cands = np.geomspace(0.08, 1.2, 20)
    h_cv, _ = m.cv_bandwidth(x, cands)
    assert h_cv < 0.55 * h_silv, f"expected h_cv ({h_cv:.3f}) << h_silv ({h_silv:.3f}) on bimodal data"
