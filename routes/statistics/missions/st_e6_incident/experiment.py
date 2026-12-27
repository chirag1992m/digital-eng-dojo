import pathlib
import numpy as np
from engine.harness import load_module
from stat_lab.datasets import make_confounded_observational, make_survival_cohort

CAUSE = "Conditioning on a post-treatment collider reverses the estimated treatment effect"


def run(m, lab, collider_strength=1.4):
    true_ate = 2.0
    true_med = float(np.log(2.0) / (0.08 * 0.55))
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy")

    lab.chart("ate_sweep", "Feature ATE as post-treatment collider feedback increases",
              "collider feedback strength", "estimated feature ATE",
              ref={"y": true_ate, "label": "True feature lift"})
    lab.chart("retention", "Treated cohort median retention (55% right-censored)",
              "pipeline", "median survival time", kind="bar",
              ref={"y": true_med, "label": "True median"})
    lab.chart("ipw_stab", "IPW ATE when 4 treated rows have extreme propensity e = 0.002",
              "pipeline", "estimated ATE", kind="bar",
              ref={"y": true_ate, "label": "True feature lift"})

    lab.status("Diagnosing causal ATE across collider feedback strengths", 0.25)
    X, A, Y, p_true, _ = make_confounded_observational(n=2000, true_ate=true_ate, seed=10)
    rng = np.random.default_rng(10)
    c_noise = rng.normal(0.0, 0.8, size=len(Y))

    for s in [0.0, 0.5, 1.0, 1.4, 2.0, 2.5]:
        col_s = s * A + 1.1 * Y + c_noise
        lab.point("ate_sweep", "this code", s, m.estimate_feature_ate(X, A, Y, col_s))
        lab.point("ate_sweep", "fixed pipeline", s, good.estimate_feature_ate(X, A, Y, col_s))

    collider = collider_strength * A + 1.1 * Y + c_noise
    ate_this = m.estimate_feature_ate(X, A, Y, collider)
    ate_good = good.estimate_feature_ate(X, A, Y, collider)

    lab.status("Comparing survival median under right-censoring", 0.6)
    times, events, arm = make_survival_cohort(n=500, hazard_ratio=0.55, seed=7)
    t_tr, e_tr = times[arm == 1], events[arm == 1]
    med_this = m.median_survival_estimate(t_tr, e_tr)
    med_good = good.median_survival_estimate(t_tr, e_tr)
    lab.bar("retention", "This code", med_this, "Median survival")
    lab.bar("retention", "Fixed pipeline", med_good, "Median survival")

    lab.status("Stress-testing IPW under extreme propensity scores", 0.85)
    e_ext = p_true.copy()
    e_ext[np.where(A == 1)[0][:4]] = 0.002
    ipw_this = m.weighted_ipw(Y, A, e_ext)
    ipw_good = good.weighted_ipw(Y, A, e_ext)
    lab.bar("ipw_stab", "This code", ipw_this, "IPW ATE")
    lab.bar("ipw_stab", "Fixed pipeline", ipw_good, "IPW ATE")

    lab.metric("Feature ATE (this code)", round(ate_this, 2), "", f"fixed = {ate_good:.2f}, true = {true_ate:.2f}")
    lab.metric("Median retention (this code)", round(med_this, 2), "time", f"fixed = {med_good:.2f}, true = {true_med:.2f}")
    lab.metric("IPW ATE with e=0.002 (this code)", round(ipw_this, 2), "", f"fixed = {ipw_good:.2f}, true = {true_ate:.2f}")

    lab.answer("cause", CAUSE)
