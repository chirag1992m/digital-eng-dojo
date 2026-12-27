import numpy as np
from cml_lab.utils import binary_log_loss, sigmoid


def test_ece_perfect_and_overconfident(m):
    """expected_calibration_error is 0 on perfectly calibrated bins and catches overconfidence"""
    # Exact bin calibration: 10% positive at p=0.1, 80% positive at p=0.8, plus boundary p=0.0 and p=1.0
    y = np.array([0] * 9 + [1] * 1 + [1] * 8 + [0] * 2 + [0, 1])
    p = np.array([0.1] * 10 + [0.8] * 10 + [0.0, 1.0])
    ece, b_acc, b_conf = m.expected_calibration_error(y, p, n_bins=10)
    assert abs(ece) < 1e-12, f"perfectly calibrated predictions should have ECE=0, got {ece}"
    assert b_acc.shape == (10,) and b_conf.shape == (10,)

    # Severely overconfident: always predicts 0.90 on 50/50 labels -> ECE = 0.40
    y_bal = np.array([0, 1] * 50)
    p_over = np.full(100, 0.90)
    ece_over, _, _ = m.expected_calibration_error(y_bal, p_over, n_bins=10)
    assert abs(ece_over - 0.40) < 1e-12, f"expected ECE=0.40, got {ece_over}"


def test_brier_decomposition_identity(m):
    """brier_decomposition satisfies Brier = Reliability - Resolution + Uncertainty"""
    # Bin-constant probabilities make Murphy's decomposition algebraically exact
    y = np.array([0] * 18 + [1] * 2 + [0] * 10 + [1] * 10 + [0] * 2 + [1] * 18)
    p = np.array([0.05] * 20 + [0.55] * 20 + [0.95] * 20)
    brier, rel, res, unc = m.brier_decomposition(y, p, n_bins=10)
    assert abs(brier - (rel - res + unc)) < 1e-12, f"identity failed: {brier} vs {rel - res + unc}"
    assert rel >= 0.0 and res >= 0.0 and abs(unc - 0.25) < 1e-12

    # Continuous probabilities match closely
    rng = np.random.default_rng(5)
    pc = rng.uniform(0.0, 1.0, size=1000)
    yc = (rng.random(1000) < pc).astype(np.int64)
    bc, relc, resc, uncc = m.brier_decomposition(yc, pc, n_bins=10)
    assert abs(bc - (relc - resc + uncc)) < 0.008


def test_platt_scaling_recovers_true_sigmoid(m):
    """platt_scaling_fit accurately recovers sigmoid(a * s + b) parameters and lowers log-loss"""
    rng = np.random.default_rng(31)
    s = rng.normal(0.0, 4.0, size=2500)
    true_a, true_b = 0.35, -0.75
    y = (rng.random(2500) < sigmoid(true_a * s + true_b)).astype(np.int64)
    a, b = m.platt_scaling_fit(s, y)
    assert abs(a - true_a) < 0.10, f"expected a ~= {true_a}, got {a}"
    assert abs(b - true_b) < 0.15, f"expected b ~= {true_b}, got {b}"
    ll_raw = binary_log_loss(y, sigmoid(s))
    ll_cal = binary_log_loss(y, sigmoid(a * s + b))
    assert ll_cal < 0.7 * ll_raw


def test_isotonic_pava_exact_and_ties(m):
    """isotonic_pava matches exact PAVA pooling, enforces monotonicity, preserves mean, and handles ties"""
    xs, yi = m.isotonic_pava([1.0, 2.0, 3.0, 4.0], [0.2, 0.8, 0.4, 0.9])
    assert np.allclose(xs, [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(yi, [0.2, 0.6, 0.6, 0.9], atol=1e-12)

    # Strictly decreasing input must pool into a single flat mean
    _, y_flat = m.isotonic_pava([1, 2, 3, 4], [1.0, 0.8, 0.4, 0.2])
    assert np.allclose(y_flat, [0.6, 0.6, 0.6, 0.6], atol=1e-12)

    # Unsorted x with ties: tied x must receive identical fitted values
    x_tie = np.array([3.0, 2.0, 1.0, 2.0])
    y_tie = np.array([0.8, 0.0, 0.5, 1.0])
    xs2, yi2 = m.isotonic_pava(x_tie, y_tie)
    assert np.all(np.diff(xs2) >= 0.0)
    assert np.all(np.diff(yi2) >= -1e-12)
    assert abs(yi2[1] - yi2[2]) < 1e-12, "tied x values must get the same isotonic value"
    assert abs(float(np.mean(yi2)) - float(np.mean(y_tie))) < 1e-12
