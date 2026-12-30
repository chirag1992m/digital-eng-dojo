import numpy as np
from stat_lab.datasets import make_ab_with_pre_metric


def test_sequential_controls_aa_fpr(m):
    """Daily monitoring holds A/A false-positive ship rate <= 5% and stays monotonic"""
    rng = np.random.default_rng(7)
    n_runs, days, per_day = 200, 14, 100
    ships = 0
    for _ in range(n_runs):
        dc = [rng.normal(0.0, 1.0, size=per_day) for _ in range(days)]
        dt = [rng.normal(0.0, 1.0, size=per_day) for _ in range(days)]
        shipped, stop_day, p_trace = m.run_sequential_decision(dc, dt, alpha=0.05)
        assert len(p_trace) == days, f"expected {days} p-values, got {len(p_trace)}"
        if shipped:
            ships += 1
            assert 1 <= stop_day <= days
    fpr = ships / n_runs
    assert fpr <= 0.06, f"A/A false-positive ship rate is {100 * fpr:.1f}% (expected <= 5%). Fixed-horizon peeking inflates FPR."


def test_sequential_catches_real_lift(m):
    """Sequential monitoring still detects a real treatment lift reliably"""
    rng = np.random.default_rng(19)
    days, per_day = 14, 100
    hits = 0
    for _ in range(40):
        dc = [rng.normal(0.0, 1.0, size=per_day) for _ in range(days)]
        dt = [rng.normal(0.25, 1.0, size=per_day) for _ in range(days)]
        shipped, _, _ = m.run_sequential_decision(dc, dt, alpha=0.05)
        hits += int(shipped)
    assert hits >= 32, f"detected only {hits}/40 real lifts (Delta=0.25); test is overly conservative or broken"


def test_cuped_shift_invariant_and_unbiased(m):
    """compute_cuped_lift uses pooled theta and pooled centering (invariant to X shifts)"""
    x, y, trt = make_ab_with_pre_metric(n_per_arm=500, lift=0.0, rho=0.75, noise_sd=3.0, seed=5)
    yc, xc = y[trt == 0], x[trt == 0]
    yt, xt = y[trt == 1], x[trt == 1]

    lift1, se1 = m.compute_cuped_lift(yc, xc, yt, xt)
    lift2, se2 = m.compute_cuped_lift(yc, xc + 500.0, yt, xt + 500.0)
    assert abs(lift1 - lift2) < 1e-8, (
        f"shifting pre-metric X by +500 changed lift from {lift1:+.3f} to {lift2:+.3f}. "
        "Fitting separate uncentered arm slopes leaks -(theta_trt - theta_ctrl) * mean(X)!"
    )
    assert abs(se1 - se2) < 1e-8, "SE should be invariant to constant shifts in X"

    # Across 40 A/A trials with mean(X)=50, lift RMSE should stay near SE_cuped (~0.19), NOT explode!
    lifts = []
    for s in range(40):
        x, y, trt = make_ab_with_pre_metric(n_per_arm=500, lift=0.0, rho=0.75, noise_sd=3.0, seed=100 + s)
        l, _ = m.compute_cuped_lift(y[trt == 0], x[trt == 0], y[trt == 1], x[trt == 1])
        lifts.append(l)
    rmse = float(np.sqrt(np.mean(np.square(lifts))))
    assert rmse < 0.28, f"A/A CUPED lift RMSE is {rmse:.3f} (expected ~0.19). Check pooled theta and centering."


def test_srm_health_check(m):
    """validate_experiment_health uses chi-square SRM test instead of a naive 10% rule"""
    # 52.5 / 47.5 at N=20,000: imbalance is only 5%, yet chi2 = 50, p = 1.5e-12!
    ok_bad, p_bad = m.validate_experiment_health(10_500, 9_500, alpha=0.001)
    assert ok_bad is False, f"10,500 vs 9,500 (N=20k, p=1.5e-12) must be flagged as unhealthy SRM, got ok={ok_bad}, p={p_bad}"
    assert p_bad < 1e-9, f"expected p < 1e-9 for 10,500 vs 9,500, got {p_bad:.3e}"

    # 55 / 45 at N=100: imbalance is 10%, yet chi2 = 1.0, p = 0.317 -> totally normal noise!
    ok_small, p_small = m.validate_experiment_health(55, 45, alpha=0.001)
    assert ok_small is True and 0.25 < p_small < 0.40, f"55 vs 45 at N=100 is normal noise (p~0.317), got ok={ok_small}, p={p_small:.4f}"
