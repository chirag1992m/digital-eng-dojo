import numpy as np
from stat_lab.real import load_berkeley
from stat_lab.datasets import make_confounded_observational
from stat_lab.math_utils import sigmoid


def _fit_propensity(X, A):
    Xd = np.column_stack([np.ones(len(A), dtype=np.float64), X])
    beta = np.zeros(Xd.shape[1], dtype=np.float64)
    for _ in range(15):
        eta = np.clip(Xd @ beta, -25.0, 25.0)
        mu = np.clip(sigmoid(eta), 1e-12, 1.0 - 1e-12)
        w = np.maximum(mu * (1.0 - mu), 1e-12)
        z = eta + (A - mu) / w
        beta_new = np.linalg.solve((Xd * w[:, None]).T @ Xd + 1e-8 * np.eye(Xd.shape[1]), Xd.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    return sigmoid(Xd @ beta)


def _eval_scenario(m, X, A, Y, scenario):
    X_good_out = np.column_stack([X, X[:, 0] ** 2])
    X_bad_feat = np.column_stack([X[:, 0] ** 2, X[:, 1], X[:, 2]])

    e_hat = _fit_propensity(X_bad_feat if scenario == "propensity" else X, A)
    X_out = X_bad_feat if scenario == "outcome" else X_good_out

    est_ipw = m.ipw_hajek(Y, A, e_hat)
    est_or, mu1, mu0 = m.outcome_regression_ate(X_out, A, Y)
    est_aipw, se_aipw = m.aipw_ate(Y, A, e_hat, mu1, mu0)
    return est_ipw, est_or, est_aipw, se_aipw


def run(m, lab, misspec="outcome"):
    true_ate = 2.0
    lab.chart("cmp", f"Estimator comparison under misspec = '{misspec}' (True ATE = 2.0)",
              "estimator", "estimated ATE", kind="bar", ref={"y": true_ate, "label": "True ATE"})
    lab.chart("dr_grid", "Doubly Robust AIPW vs single-model estimators across all 3 scenarios",
              "scenario", "mean ATE (30 cohorts)", kind="bar", ref={"y": true_ate, "label": "True ATE"})

    lab.status("Evaluating estimators on confounded observational cohort", 0.2)
    X, A, Y, _, collider = make_confounded_observational(n=2500, true_ate=true_ate, seed=42)
    est_naive = m.naive_ate(Y, A)
    est_ipw, est_or, est_aipw, se_aipw = _eval_scenario(m, X, A, Y, misspec)
    est_collider, _, _ = m.outcome_regression_ate(
        np.column_stack([X, X[:, 0] ** 2, collider]), A, Y
    )

    lab.bar("cmp", "Naive (unadjusted)", est_naive, "ATE")
    lab.bar("cmp", "IPW (Hajek)", est_ipw, "ATE")
    lab.bar("cmp", "Outcome regression", est_or, "ATE")
    lab.bar("cmp", "Doubly Robust AIPW", est_aipw, "ATE")
    lab.bar("cmp", "Adjusted for collider!", est_collider, "ATE")

    # Monte Carlo average across all 3 misspecification scenarios
    scenarios = ["none", "outcome", "propensity"]
    mc = {sc: {"ipw": [], "or": [], "aipw": []} for sc in scenarios}
    for s_idx, sc in enumerate(scenarios):
        lab.status(f"Monte Carlo verification: scenario '{sc}'", 0.35 + 0.2 * s_idx)
        for seed in range(30):
            Xs, As, Ys, _, _ = make_confounded_observational(n=1500, true_ate=true_ate, seed=200 + seed)
            ipw_s, or_s, aipw_s, _ = _eval_scenario(m, Xs, As, Ys, sc)
            mc[sc]["ipw"].append(ipw_s)
            mc[sc]["or"].append(or_s)
            mc[sc]["aipw"].append(aipw_s)
        label = {"none": "Both right", "outcome": "Outcome wrong", "propensity": "Propensity wrong"}[sc]
        lab.bar("dr_grid", label, float(np.mean(mc[sc]["ipw"])), "IPW (Hajek)")
        lab.bar("dr_grid", label, float(np.mean(mc[sc]["or"])), "Outcome Reg")
        lab.bar("dr_grid", label, float(np.mean(mc[sc]["aipw"])), "AIPW (DR)")

    lab.metric("Naive ATE", round(est_naive, 2), "", f"bias = {est_naive - true_ate:+.2f}")
    lab.metric("IPW (Hajek) ATE", round(est_ipw, 2), "", f"scenario: {misspec}")
    lab.metric("Outcome Reg ATE", round(est_or, 2), "", f"scenario: {misspec}")
    lab.metric("Doubly Robust AIPW", round(est_aipw, 2), f"± {1.96 * se_aipw:.2f}", "95% influence-function CI")
    lab.metric("With collider control", round(est_collider, 2), "", "sign flipped by collider bias!")

    _real_data(m, lab)
    lab.answer("aipw_ate", round(est_aipw, 2))
    lab.answer("collider_ate", round(est_collider, 2))

    all_dr_ok = all(abs(np.mean(mc[sc]["aipw"]) - true_ate) < 0.2 for sc in scenarios)
    ok = (
        abs(est_aipw - true_ate) < 0.25
        and all_dr_ok
        and abs(est_naive - true_ate) > 1.0
        and abs(est_collider - true_ate) > 1.0
    )
    lab.goal(ok, f"AIPW = {est_aipw:.2f} (true {true_ate:.2f}); naive = {est_naive:.2f}, collider-adjusted = {est_collider:.2f}.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    dept, female, admitted = load_berkeley()
    A, Y = female.astype(np.float64), admitted.astype(np.float64)
    D = np.eye(6)[dept][:, 1:]
    e = np.array([np.mean(A[dept == d]) for d in range(6)])[dept]
    naive = m.naive_ate(Y, A)
    ipw = m.ipw_hajek(Y, A, e)
    reg, mu1, mu0 = m.outcome_regression_ate(D, A, Y)
    dr, se = m.aipw_ate(Y, A, e, mu1, mu0)
    lab.chart("real_berkeley", "Real data: Berkeley admissions 1973, women's minus men's admission rate (4526 applicants)", "comparison", "difference (pp)", kind="bar", ref={"y": 0.0, "label": "no gap"})
    for name, v in (("as reported", naive), ("IPW by department", ipw), ("regression by department", reg), ("doubly robust", dr)):
        lab.bar("real_berkeley", name, 100.0 * v, "women − men")
    lab.metric("Berkeley: raw admission gap", 100.0 * naive, "pp", f"{100 * dr:+.1f} ± {196 * se:.1f} pp once both sexes have the same mix of departments")
