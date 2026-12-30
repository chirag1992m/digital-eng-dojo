import math
import numpy as np


def test_psi_known_value(m):
    """population_stability_index matches a hand calculation and is 0 for identical samples"""
    ref = np.arange(100.0)
    assert abs(m.population_stability_index(ref, ref)) < 1e-12
    cur = np.r_[np.full(80, 10.0), np.full(20, 90.0)]
    want = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    got = m.population_stability_index(ref, cur, n_bins=2)
    assert abs(got - want) < 1e-9, f"expected {want:.4f}, got {got:.4f}"
    far = m.population_stability_index(ref, ref + 1000.0)
    assert np.isfinite(far) and far > 5.0, "an empty bin must give a large finite PSI"


def test_ks_known_values(m):
    """two_sample_ks is the largest CDF gap, handles ties, and ignores order"""
    assert m.two_sample_ks([1, 2, 3], [4, 5, 6]) == 1.0
    assert m.two_sample_ks([3, 1, 2], [2, 3, 1]) == 0.0
    assert abs(m.two_sample_ks([1, 2, 3, 4], [3, 4, 5, 6]) - 0.5) < 1e-12
    assert abs(m.two_sample_ks([0, 0, 0, 1], [0, 1, 1, 1]) - 0.5) < 1e-12, "ties must be counted together"


def test_mmd_is_unbiased(m):
    """rbf_mmd_sq leaves out the diagonal, averages near 0 without drift, and grows with a shift"""
    X, Y = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0]])
    e = math.exp
    want = e(-1.0) + e(-4.0) - 2.0 * (1.0 + e(-4.0) + e(-1.0) + e(-1.0)) / 4.0
    got = m.rbf_mmd_sq(X, Y, gamma=1.0)
    assert abs(got - want) < 1e-12, f"expected {want:.4f}, got {got:.4f} (is the diagonal of Kxx excluded?)"
    rng = np.random.default_rng(0)
    null = [m.rbf_mmd_sq(rng.normal(size=(40, 2)), rng.normal(size=(40, 2)), 0.5) for _ in range(60)]
    assert abs(float(np.mean(null))) < 0.006, f"average without drift should be about 0, got {np.mean(null):.4f}"
    assert m.rbf_mmd_sq(rng.normal(size=(80, 2)), rng.normal(size=(80, 2)) + 1.0, 0.5) > 0.1


def test_adversarial_auc_null_and_shift(m):
    """adversarial_validation_auc is near 0.5 without drift and high after a mean shift"""
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(300, 3)), rng.normal(size=(300, 3))
    auc = m.adversarial_validation_auc(A, B, seed=0)
    assert 0.40 < auc < 0.60, f"no drift should give an AUC near 0.5, got {auc:.3f} (score only held-out rows)"
    assert m.adversarial_validation_auc(A, B + np.array([1.5, 0.0, 0.0]), seed=0) > 0.8


def test_correlation_only_shift(m):
    """correlation-only drift leaves KS at 0 but raises MMD and adversarial AUC"""
    rng = np.random.default_rng(2)
    z = rng.normal(size=(400, 1))
    A = np.hstack([z, z + 0.3 * rng.normal(size=(400, 1))])
    B = np.column_stack([A[:, 0], rng.permutation(A[:, 1])])
    assert m.two_sample_ks(A[:, 1], B[:, 1]) == 0.0
    assert m.rbf_mmd_sq(A, B, 0.5) > 0.02
    assert m.adversarial_validation_auc(A, B, seed=0) > 0.75, "the classifier needs product features to see a correlation"
