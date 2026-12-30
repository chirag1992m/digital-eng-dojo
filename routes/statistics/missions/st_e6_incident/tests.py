import numpy as np
from stat_lab.datasets import make_confounded_observational, make_survival_cohort


def test_no_collider_bias(m):
    """estimate_feature_ate ignores post-treatment collider and recovers positive ATE"""
    X, A, Y, _, collider = make_confounded_observational(n=2500, true_ate=2.0, seed=0)
    ate = m.estimate_feature_ate(X, A, Y, collider)
    assert abs(ate - 2.0) < 0.2, (
        f"estimated ATE is {ate:.2f} (true is +2.00). Conditioning on a post-treatment collider reverses the effect."
    )
    # Changing the collider must not change the estimated causal effect
    ate_alt = m.estimate_feature_ate(X, A, Y, collider * 5.0 + 3.0)
    assert abs(ate - ate_alt) < 1e-8, "post-treatment collider must not enter the regression controls"


def test_kaplan_meier_median(m):
    """median_survival_estimate respects right-censored users instead of dropping them"""
    times, events, arm = make_survival_cohort(n=1000, hazard_ratio=0.55, seed=1)
    t_tr, e_tr = times[arm == 1], events[arm == 1]
    true_med = float(np.log(2.0) / (0.08 * 0.55))  # ~15.75
    est_med = m.median_survival_estimate(t_tr, e_tr)
    assert abs(est_med - true_med) < 4.0, (
        f"estimated median survival is {est_med:.2f} vs true {true_med:.2f}. Are right-censored users being dropped?"
    )


def test_stabilized_clipped_ipw(m):
    """weighted_ipw clips extreme propensities and uses Hajek normalization"""
    X, A, Y, p_true, _ = make_confounded_observational(n=2000, true_ate=2.0, seed=2)
    e_extreme = p_true.copy()
    # Inject a few near-zero propensities among treated rows
    treated_idx = np.where(A == 1)[0][:4]
    e_extreme[treated_idx] = 0.002
    est = m.weighted_ipw(Y, A, e_extreme)
    assert abs(est - 2.0) < 0.45, (
        f"IPW estimate exploded to {est:.2f} (true 2.00) under extreme propensities e=0.002. Clip e and normalize weights."
    )
    # Shift invariance verifies Hajek normalization
    est_shifted = m.weighted_ipw(Y + 50.0, A, e_extreme)
    assert abs(est - est_shifted) < 1e-6, (
        f"weighted_ipw changed from {est:.2f} to {est_shifted:.2f} when adding +50 to Y. Use Hajek weight normalization."
    )
