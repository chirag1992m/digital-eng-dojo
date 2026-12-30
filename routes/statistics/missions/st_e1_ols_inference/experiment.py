import numpy as np
from stat_lab.real import load_wine
from stat_lab.math_utils import t_ppf


def _simulate_coverage(m, hetero_power, n=140, n_trials=450, seed=0):
    rng = np.random.default_rng(seed)
    true_slope = 2.0
    t_crit = t_ppf(0.975, n - 2)
    cov_c, cov_h = 0, 0
    for _ in range(n_trials):
        x = rng.normal(0.0, 1.0, size=n)
        X = np.column_stack([np.ones(n), x])
        sd = np.sqrt(0.05 + np.abs(x) ** hetero_power) if hetero_power > 0 else np.ones(n)
        y = 1.0 + true_slope * x + rng.normal(0.0, sd)
        beta, resid, lev = m.ols_fit(X, y)
        se_c, se_h = m.hc3_se(X, resid, lev)
        if abs(beta[1] - true_slope) <= t_crit * se_c[1]:
            cov_c += 1
        if abs(beta[1] - true_slope) <= t_crit * se_h[1]:
            cov_h += 1
    return 100.0 * cov_c / n_trials, 100.0 * cov_h / n_trials


def run(m, lab, hetero_power=2.0):
    lab.chart("cov", "95% CI coverage vs heteroskedasticity exponent p (Var ~ |x|^p)",
              "exponent p", "empirical coverage (%)", ref={"y": 95.0, "label": "Nominal 95%"})
    lab.chart("cooks", "Cook's distance across 40 observations (obs #40 is a high-leverage outlier)",
              "observation index", "Cook's D", kind="scatter", ref={"y": 0.1, "label": "4/n rule"})
    lab.chart("vif_bar", "Variance Inflation Factor with collinear predictors",
              "predictor", "VIF", kind="bar", ref={"y": 10.0, "label": "VIF = 10"})

    powers = [0.0, 1.0, 2.0, 3.0, 4.0]
    results = {}
    for idx, pwr in enumerate(powers):
        lab.status(f"Monte Carlo CI coverage at exponent p = {pwr:.1f}", 0.1 + 0.65 * idx / len(powers))
        cc, ch = _simulate_coverage(m, pwr, n=140, n_trials=450, seed=100 + idx)
        results[pwr] = (cc, ch)
        lab.point("cov", "Classical OLS SE", pwr, cc)
        lab.point("cov", "HC3 sandwich SE", pwr, ch)

    if hetero_power in results:
        cc_sel, ch_sel = results[hetero_power]
    else:
        cc_sel, ch_sel = _simulate_coverage(m, hetero_power, n=140, n_trials=450, seed=77)

    # High-leverage outlier demo
    lab.status("Inspecting leverage, Cook's distance, and VIF", 0.85)
    rng = np.random.default_rng(17)
    x_clean = rng.normal(0.0, 1.0, size=39)
    y_clean = 1.0 + 2.0 * x_clean + rng.normal(0.0, 0.5, size=39)
    beta_clean, _, _ = m.ols_fit(np.column_stack([np.ones(39), x_clean]), y_clean)

    x_out = np.append(x_clean, 5.2)
    y_out = np.append(y_clean, -2.5)
    X_out = np.column_stack([np.ones(40), x_out])
    beta_out, resid_out, lev_out = m.ols_fit(X_out, y_out)
    cd = m.cooks_distance(resid_out, lev_out, 2)
    for i in range(40):
        series = "High-leverage outlier" if i == 39 else "Regular points"
        lab.point("cooks", series, i + 1, float(cd[i]))

    # Collinearity / VIF demo
    n_v = 250
    z1 = rng.normal(size=n_v)
    z2 = 0.95 * z1 + rng.normal(0.0, 0.31, size=n_v)
    z3 = rng.normal(size=n_v)
    vifs = m.vif(np.column_stack([z1, z2, z3]))
    for name, val in zip(["x1 (collinear)", "x2 = 0.95*x1 + noise", "x3 (independent)"], vifs):
        lab.bar("vif_bar", name, float(val), "VIF")

    lab.metric("Classical 95% CI coverage", round(cc_sel, 1), "%", f"at Var ~ |x|^{hetero_power:g}")
    lab.metric("HC3 sandwich 95% CI coverage", round(ch_sel, 1), "%", "target: 95%")
    lab.metric("Slope before → after 1 outlier", round(float(beta_out[1]), 2),
               f"(was {beta_clean[1]:.2f})", f"Cook's D = {cd[-1]:.2f}, h_ii = {lev_out[-1]:.2f}")
    lab.metric("Max collinear VIF", round(float(np.max(vifs)), 1), "", f"independent x3 VIF = {vifs[2]:.2f}")

    _real_data(m, lab)
    lab.answer("classical_cov", round(cc_sel, 1))
    lab.answer("hc3_cov", round(ch_sel, 1))
    ok = (91.0 <= ch_sel <= 98.0) and (hetero_power == 0.0 or (ch_sel - cc_sel) >= 12.0)
    lab.goal(ok, f"HC3 coverage {ch_sel:.1f}% vs classical OLS {cc_sel:.1f}% at p={hetero_power:g}; outlier Cook's D = {cd[-1]:.2f}.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    W, white = load_wine()
    names = ["fixed acidity", "volatile acidity", "residual sugar", "chlorides", "free sulfur dioxide", "density", "pH", "sulphates", "alcohol"]
    A = np.column_stack([W[k][white == 1] for k in names])
    y = W["quality"][white == 1]
    X = np.column_stack([np.ones(len(A)), (A - A.mean(axis=0)) / A.std(axis=0)])
    _, resid, lev = m.ols_fit(X, y)
    se, hc3 = m.hc3_se(X, resid, lev)
    v = m.vif(X)
    cook = m.cooks_distance(resid, lev, X.shape[1])
    lab.chart("real_wine", "Real data: what explains white wine quality? (4898 wines)", "measurement", "variance inflation factor", kind="bar", ref={"y": 10.0, "label": "usual warning level"})
    v = np.asarray(v)[-len(names):]
    for name, x in zip(names, v):
        lab.bar("real_wine", name, float(x), "VIF")
    j = int(np.argmax(hc3[1:] / se[1:]))
    top = int(np.argmax(cook))
    lab.metric("Wine: VIF of density", float(v[names.index("density")]), "", "density is nearly determined by sugar and alcohol")
    lab.metric("Wine: largest HC3 / classical SE ratio", float(hc3[1 + j] / se[1 + j]), "x", f"for {names[j]}; largest Cook's distance {cook[top]:.2f} (a wine with {W['residual sugar'][white == 1][top]:.0f} g/L sugar)")
