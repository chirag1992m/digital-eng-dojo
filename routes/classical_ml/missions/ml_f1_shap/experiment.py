import numpy as np
from cml_lab.real import load_wine, wine_feature_names
from cml_lab.utils import r2_score


def _true_fn(X):
    return 3.0 * X[:, 0] + 2.0 * X[:, 1] + 4.0 * X[:, 0] * X[:, 1] + 0.0 * X[:, 2] + 1.5 * X[:, 3]


def _make_correlated_data(corr, n=300, seed=42):
    rng = np.random.default_rng(seed)
    X_core = rng.normal(0.0, 1.0, size=(n, 4))
    # Center x1 so E[x1] == 0 exactly (clean PDP vs ICE demonstration)
    X_core[:, 1] -= np.mean(X_core[:, 1])
    eps = rng.normal(0.0, 1.0, size=n)
    c = float(np.clip(corr, -0.999, 0.999))
    x4 = c * X_core[:, 0] + float(np.sqrt(max(0.0, 1.0 - c * c))) * eps
    X = np.column_stack([X_core, x4])
    y = _true_fn(X) + rng.normal(0.0, 0.5, size=n)
    return X, y


def _fit_ridge_interaction(X, y, alpha=100.0):
    def _phi(Z):
        return np.column_stack([Z, Z[:, 0] * Z[:, 1], Z[:, 4] * Z[:, 1]])

    Phi = _phi(X)
    p_mean = np.mean(Phi, axis=0)
    y_mean = float(np.mean(y))
    Pc = Phi - p_mean
    w = np.linalg.solve(Pc.T @ Pc + float(alpha) * np.eye(Phi.shape[1]), Pc.T @ (y - y_mean))
    b = float(y_mean - np.dot(p_mean, w))

    def predict_fn(Z):
        return _phi(Z) @ w + b

    return predict_fn, w


def run(m, lab, corr=0.95):
    corr = float(corr)
    names = ["x0 (signal)", "x1 (interact)", "x2 (dummy)", "x3 (linear)", "x4 (twin of x0)"]

    lab.status("Verifying exact Shapley axioms on f(x) = 3x0 + 2x1 + 4x0*x1 + 1.5x3", 0.2)
    X_cur, y_cur = _make_correlated_data(corr, n=300, seed=42)
    X_bg = X_cur[:80]
    x_probe = np.array([1.2, 1.0, 2.5, 0.8, 1.15], dtype=np.float64)
    phi_exact = m.exact_shapley_values(_true_fn, x_probe, X_bg)
    fx_probe = float(_true_fn(x_probe[None, :])[0])
    base_val = float(np.mean(_true_fn(X_bg)))
    eff_residual = abs(float(np.sum(phi_exact)) - (fx_probe - base_val))
    dummy_phi = float(phi_exact[2])

    lab.chart(
        "shap_probe",
        f"Exact Shapley values at probe x = [1.2, 1.0, 2.5, 0.8, 1.15] (f(x) − E[f] = {fx_probe - base_val:.2f})",
        "feature",
        "Shapley value φ_i",
        kind="bar",
    )
    for name, val in zip(names, phi_exact):
        lab.bar("shap_probe", name, float(val), "exact Shapley")

    lab.status("Comparing permutation importance vs Shapley under correlated twin x4", 0.55)
    X_zero, y_zero = _make_correlated_data(0.0, n=300, seed=42)
    pred_zero, _ = _fit_ridge_interaction(X_zero, y_zero, alpha=100.0)
    pred_cur, _ = _fit_ridge_interaction(X_cur, y_cur, alpha=100.0)

    pi_zero = m.permutation_importance(pred_zero, X_zero, y_zero, r2_score, n_repeats=12, seed=7)
    pi_cur = m.permutation_importance(pred_cur, X_cur, y_cur, r2_score, n_repeats=12, seed=7)

    # Mean |Shapley| over 20 representative rows on the fitted Ridge interaction model
    shap_abs_cur = np.mean(
        [np.abs(m.exact_shapley_values(pred_cur, X_cur[i], X_bg[:40])) for i in range(20)],
        axis=0,
    )
    shap_abs_zero = np.mean(
        [np.abs(m.exact_shapley_values(pred_zero, X_zero[i], X_zero[:40])) for i in range(20)],
        axis=0,
    )

    lab.chart(
        "twin_pi",
        f"Permutation importance (R² drop): independent (ρ=0) vs correlated twin (ρ={corr:.2f})",
        "feature",
        "mean R² drop when shuffled",
        kind="bar",
    )
    for name, v0, vc in zip(names, pi_zero, pi_cur):
        lab.bar("twin_pi", name, float(v0), "ρ = 0.00 (independent)")
        lab.bar("twin_pi", name, float(vc), f"ρ = {corr:.2f} (correlated)")

    lab.chart(
        "twin_shap",
        f"Mean |Shapley| attribution on Ridge interaction model (ρ = {corr:.2f})",
        "feature",
        "mean |φ_i|",
        kind="bar",
    )
    for name, v0, vc in zip(names, shap_abs_zero, shap_abs_cur):
        lab.bar("twin_shap", name, float(v0), "ρ = 0.00 (independent)")
        lab.bar("twin_shap", name, float(vc), f"ρ = {corr:.2f} (correlated)")

    lab.status("Plotting Partial Dependence vs individual ICE curves for x0", 0.85)
    grid = np.linspace(-2.0, 2.0, 21)
    pdp_x0 = m.partial_dependence(_true_fn, X_cur, 0, grid)
    pdp_slope = float((pdp_x0[-1] - pdp_x0[0]) / (grid[-1] - grid[0]))

    # Construct 4 representative ICE rows spanning negative to positive x1
    ice_x1_vals = [-1.5, -0.5, 0.5, 1.5]
    ice_curves = []
    for x1_v in ice_x1_vals:
        row = np.array([[0.0, x1_v, 0.0, 0.0, 0.0]], dtype=np.float64)
        ice_curves.append(m.partial_dependence(_true_fn, row, 0, grid))

    lab.chart(
        "pdp_ice",
        "PDP hides the +4*x0*x1 interaction; ICE curves reveal crossing slopes",
        "x0",
        "predicted f(x)",
    )
    for g, pv in zip(grid, pdp_x0):
        lab.point("pdp_ice", "PDP (average across all rows)", float(g), float(pv))
    for x1_v, curve in zip(ice_x1_vals, ice_curves):
        for g, iv in zip(grid, curve):
            lab.point("pdp_ice", f"ICE (x1 = {x1_v:+.1f})", float(g), float(iv))

    # Benchmark shrinkage at ρ = 0.95 vs ρ = 0.00
    X_95, y_95 = _make_correlated_data(0.95, n=300, seed=42)
    pred_95, _ = _fit_ridge_interaction(X_95, y_95, alpha=100.0)
    pi_95 = m.permutation_importance(pred_95, X_95, y_95, r2_score, n_repeats=12, seed=7)
    drop_pct_cur = 100.0 * float((pi_zero[0] - pi_cur[0]) / max(pi_zero[0], 1e-12))
    drop_pct_95 = 100.0 * float((pi_zero[0] - pi_95[0]) / max(pi_zero[0], 1e-12))

    ice_hi_slope = float((ice_curves[-1][-1] - ice_curves[-1][0]) / (grid[-1] - grid[0]))
    ice_lo_slope = float((ice_curves[0][-1] - ice_curves[0][0]) / (grid[-1] - grid[0]))

    lab.metric("Shapley efficiency residual", eff_residual, "", "must be < 1e-12")
    lab.metric("Dummy feature φ(x2)", dummy_phi, "", "exact null-player axiom")
    lab.metric("x0 PI shrinkage vs ρ=0", drop_pct_cur, "%", f"at ρ = {corr:.2f} (ρ=0.95: {drop_pct_95:.1f}%)")
    lab.metric("PDP slope of x0", pdp_slope, "", f"ICE slopes: {ice_lo_slope:+.1f} to {ice_hi_slope:+.1f}")

    _real_data(m, lab)
    lab.answer("pi_drop_pct", drop_pct_95)
    lab.answer("pdp_slope", pdp_slope)

    ok = (
        eff_residual < 1e-12
        and abs(dummy_phi) < 1e-12
        and drop_pct_95 > 40.0
        and abs(pdp_slope - 3.0) < 0.1
        and (ice_hi_slope - ice_lo_slope) > 8.0
    )
    lab.goal(
        ok,
        f"Efficiency err = {eff_residual:.1e}, φ(x2) = {dummy_phi:.1e}, x0 PI shrink at ρ=0.95 = {drop_pct_95:.1f}% (>40%), PDP slope = {pdp_slope:.2f} vs ICE [{ice_lo_slope:+.1f}, {ice_hi_slope:+.1f}].",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, q, _ = load_wine(1200, color="white")
    cols = [7, 3, 10, 1, 9, 8]
    names = [wine_feature_names()[c] for c in cols]
    Z = (X[:, cols] - X[:, cols].mean(axis=0)) / X[:, cols].std(axis=0)
    y = q - np.mean(q)
    w = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(6), Z.T @ y)
    pi = m.permutation_importance(lambda A: A @ w, Z, y, r2_score, n_repeats=5, seed=0)
    phi = np.mean([np.abs(m.exact_shapley_values(lambda A: A @ w, Z[i], Z[:60])) for i in range(40)], axis=0)
    lab.chart("real_wine", "Real data: what predicts white wine quality? (linear model, share of total importance)", "feature", "share (%)", kind="bar")
    for name, a, b in zip(names, 100.0 * pi / pi.sum(), 100.0 * phi / phi.sum()):
        lab.bar("real_wine", name, float(a), "permutation importance")
        lab.bar("real_wine", name, float(b), "mean |Shapley|")
    lab.metric("Wine: corr(density, residual sugar)", float(np.corrcoef(Z[:, 0], Z[:, 1])[0, 1]), "", "correlated twins: read their importances together")
