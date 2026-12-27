import math
import numpy as np
from stat_lab.math_utils import norm_sf


def test_fixed_horizon_z(m):
    """fixed_horizon_z computes exact z-statistic and two-sided p-value"""
    z, p = m.fixed_horizon_z(0.196, 0.10)
    assert abs(z - 1.96) < 1e-9, f"expected z=1.96, got {z}"
    assert abs(p - 0.0499958) < 1e-4, f"expected p~0.0500, got {p}"
    z0, p0 = m.fixed_horizon_z(0.0, 0.5)
    assert z0 == 0.0 and abs(p0 - 1.0) < 1e-9, f"diff=0 should give (0, 1), got ({z0}, {p0})"


def test_obf_boundaries(m):
    """O'Brien-Fleming boundaries match fixed z at K=1, decrease strictly, and control alpha"""
    b1 = m.obrien_fleming_boundary(0.05, 1)
    assert len(b1) == 1 and abs(b1[0] - 1.959964) < 1e-4, f"for 1 look expected [1.96], got {b1}"

    b5 = m.obrien_fleming_boundary(0.05, 5)
    assert len(b5) == 5, f"expected length 5, got {len(b5)}"
    assert np.all(np.diff(b5) < 0), f"boundaries must strictly decrease across looks, got {b5}"
    assert b5[0] > 4.0 and b5[-1] > 1.95, f"early look must be conservative (>4.0), got {b5}"
    total_spent = float(np.sum([2.0 * norm_sf(z) for z in b5]))
    assert total_spent <= 0.05 + 1e-9, f"total incremental alpha spent {total_spent:.5f} exceeds 0.05"

    # High look count must not produce inf/nan at look 1
    b20 = m.obrien_fleming_boundary(0.05, 20)
    assert np.all(np.isfinite(b20)), f"20-look boundaries contain non-finite values: {b20}"
    assert np.all(np.diff(b20) < 0), f"20-look boundaries must decrease strictly: {b20}"


def test_msprt_closed_form_and_monotonic(m):
    """msprt_pvalue matches exact mixture Bayes factor and is monotonically non-increasing"""
    sigma2, tau2, n = 2.0, 0.04, 500.0
    mean_diff = 0.25
    sum_diff = n * mean_diff
    lam = math.sqrt(sigma2 / (sigma2 + n * tau2)) * math.exp(
        (n ** 2) * tau2 * (mean_diff ** 2) / (2.0 * sigma2 * (sigma2 + n * tau2))
    )
    want_p = min(1.0, 1.0 / lam)
    got_p = m.msprt_pvalue(sum_diff, n, sigma2, tau2=tau2)
    assert abs(got_p - want_p) < 1e-8, f"expected {want_p:.8f}, got {got_p:.8f}"

    # Zero effect -> p = 1.0
    assert abs(m.msprt_pvalue(0.0, 100.0, 2.0, tau2=0.04) - 1.0) < 1e-9

    # Running sequence must be non-increasing even if sum_diff shrinks back to 0!
    ns = np.array([100.0, 200.0, 300.0, 400.0])
    sds = np.array([10.0, 75.0, 5.0, 0.0])
    ps = m.msprt_pvalue(sds, ns, 2.0, tau2=0.04)
    assert ps.shape == (4,), f"expected shape (4,), got {ps.shape}"
    assert np.all(np.diff(ps) <= 1e-12), f"always-valid p-values must be non-increasing, got {ps}"
    assert ps[1] < 0.05 and abs(ps[3] - ps[1]) < 1e-12, f"running max should preserve peak evidence: {ps}"


def test_msprt_always_valid_null(m):
    """msprt_pvalue keeps false-positive rate <= 5% under continuous peeking on A/A noise"""
    rng = np.random.default_rng(12)
    n_runs, n_looks, batch = 300, 20, 50
    ns = np.arange(1, n_looks + 1, dtype=np.float64) * batch
    sigma2 = 2.0
    fp = 0
    for _ in range(n_runs):
        # Paired differences D_i ~ N(0, sigma2) summed per batch -> batch sum ~ N(0, batch * sigma2)
        batch_sums = rng.normal(0.0, math.sqrt(batch * sigma2), size=n_looks)
        cum_sums = np.cumsum(batch_sums)
        ps = m.msprt_pvalue(cum_sums, ns, sigma2, tau2=0.04)
        if np.any(ps <= 0.05):
            fp += 1
    fpr = fp / n_runs
    assert fpr <= 0.055, f"mSPRT A/A peeking FPR={fpr:.3f} exceeded 0.055"
