import numpy as np
from stat_lab.real import load_snow_cholera


def _sim_iv(rng, n, z_strength, true_beta=1.5):
    U = rng.normal(size=n)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float64)
    D = z_strength * Z + 0.9 * U + rng.normal(0.0, 0.75, size=n)
    Y = 2.0 + true_beta * D + 1.4 * U + rng.normal(0.0, 0.4, size=n)
    return Y, D, Z


def _ols_slope(y, d):
    X = np.column_stack([np.ones(len(y), dtype=np.float64), d])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def run(m, lab, z_strength=0.5):
    true_beta = 1.5
    true_did = 2.5

    lab.chart("iv_cmp", f"Causal effect with unobserved confounding U (z_strength = {z_strength})",
              "estimator", "estimated effect", kind="bar", ref={"y": true_beta, "label": "True causal effect"})
    lab.chart("iv_sweep", "Weak-instrument explosion: 2SLS RMSE vs first-stage F-statistic",
              "mean first-stage F", "estimator RMSE (log-like sweep)", logx=True)
    lab.chart("did_panel", "Panel Difference-in-Differences: parallel trends vs diverging pre-trend",
              "period (policy starts at t = 6)", "group mean outcome")

    # 1. Single cohort at active z_strength
    lab.status(f"Running 2SLS encouragement design (z_strength = {z_strength})", 0.15)
    rng = np.random.default_rng(12)
    Y, D, Z = _sim_iv(rng, n=1600, z_strength=z_strength, true_beta=true_beta)
    ols_est = _ols_slope(Y, D)
    iv_est, iv_se, f_stat = m.iv_2sls(Y, D, Z)

    lab.bar("iv_cmp", "Naive OLS (confounded)", ols_est, "Estimate")
    lab.bar("iv_cmp", "2SLS IV", iv_est, "Estimate")

    # 2. Sweep instrument strength from weak (F ~ 3) to strong (F > 150)
    strengths = [0.08, 0.15, 0.25, 0.40, 0.50, 0.75, 1.00]
    n_mc = 60
    for idx, zs in enumerate(strengths):
        lab.status(f"Sweeping instrument strength {zs:.2f}", 0.25 + 0.5 * idx / len(strengths))
        iv_errs, ols_errs, fs = [], [], []
        for k in range(n_mc):
            rng_k = np.random.default_rng(1000 + idx * 200 + k)
            Yk, Dk, Zk = _sim_iv(rng_k, n=1200, z_strength=zs, true_beta=true_beta)
            b_iv, _, f_k = m.iv_2sls(Yk, Dk, Zk)
            # Clip extreme weak-instrument Cauchy tails for readable RMSE chart
            iv_errs.append(np.clip(b_iv - true_beta, -8.0, 8.0))
            ols_errs.append(_ols_slope(Yk, Dk) - true_beta)
            fs.append(f_k)
        mean_f = float(np.mean(fs))
        lab.point("iv_sweep", "2SLS IV RMSE", mean_f, float(np.sqrt(np.mean(np.square(iv_errs)))))
        lab.point("iv_sweep", "Naive OLS RMSE", mean_f, float(np.sqrt(np.mean(np.square(ols_errs)))))

    # 3. Panel DiD: parallel trends vs violated pre-trend
    lab.status("Evaluating panel DiD and parallel-trends diagnostic", 0.85)
    rng_d = np.random.default_rng(33)
    T, pre_len, n_grp = 10, 6, 400
    t_idx = np.arange(T, dtype=np.float64)
    common = 10.0 + 0.4 * t_idx
    ctrl_means, treat_par_means, treat_bad_means = [], [], []
    ctrl_pre, ctrl_post, tpar_pre, tpar_post, tbad_pre, tbad_post = [], [], [], [], [], []

    for ti in range(T):
        post = 1.0 if ti >= pre_len else 0.0
        c_obs = common[ti] + rng_d.normal(0.0, 1.0, size=n_grp)
        tp_obs = common[ti] + 3.0 + true_did * post + rng_d.normal(0.0, 1.0, size=n_grp)
        tb_obs = common[ti] + 3.0 + 0.55 * ti + true_did * post + rng_d.normal(0.0, 1.0, size=n_grp)
        ctrl_means.append(float(np.mean(c_obs)))
        treat_par_means.append(float(np.mean(tp_obs)))
        treat_bad_means.append(float(np.mean(tb_obs)))
        lab.point("did_panel", "Control", ti, ctrl_means[-1])
        lab.point("did_panel", "Treated (parallel trends)", ti, treat_par_means[-1])
        lab.point("did_panel", "Treated (steeper pre-trend)", ti, treat_bad_means[-1])
        if ti == pre_len - 1:
            ctrl_pre, tpar_pre, tbad_pre = c_obs, tp_obs, tb_obs
        elif ti == pre_len:
            ctrl_post, tpar_post, tbad_post = c_obs, tp_obs, tb_obs

    did_par, did_par_se = m.did_estimate(tpar_pre, tpar_post, ctrl_pre, ctrl_post)
    did_bad, _ = m.did_estimate(tbad_pre, tbad_post, ctrl_pre, ctrl_post)
    slope_par, p_par = m.parallel_trends_check(treat_par_means, ctrl_means, pre_len)
    slope_bad, p_bad = m.parallel_trends_check(treat_bad_means, ctrl_means, pre_len)

    lab.metric("Naive OLS (confounded)", round(ols_est, 2), "", f"true = {true_beta:.2f}, bias = {ols_est - true_beta:+.2f}")
    lab.metric("2SLS IV estimate", round(iv_est, 2), f"± {1.96 * iv_se:.2f}", f"F = {f_stat:.1f} ({'strong' if f_stat > 10 else 'WEAK!'})")
    lab.metric("DiD (parallel trends)", round(did_par, 2), f"± {1.96 * did_par_se:.2f}", f"pre-trend p = {p_par:.2f}")
    lab.metric("DiD (violated pre-trend)", round(did_bad, 2), "", f"pre-trend slope = {slope_bad:+.2f}, p = {p_bad:.4f}")

    _real_data(m, lab)
    lab.answer("ols_bias_est", round(ols_est, 2))
    lab.answer("first_stage_f", round(f_stat, 1))

    ok = (
        abs(ols_est - true_beta) > 0.7
        and abs(did_par - true_did) < 0.45
        and abs(slope_par) < 0.15
        and p_bad < 0.01
        and (z_strength < 0.3 or (f_stat > 10.0 and abs(iv_est - true_beta) < 0.45))
    )
    lab.goal(ok, f"2SLS = {iv_est:.2f} (F = {f_stat:.1f}) vs naive OLS = {ols_est:.2f}; parallel-trends DiD = {did_par:.2f} (true {true_did:.2f}).")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    before, after, mixed = load_snow_cholera()
    a0, a1, b0, b1 = np.log(before[mixed == 1]), np.log(after[mixed == 1]), np.log(before[mixed == 0]), np.log(after[mixed == 0])
    est, se = m.did_estimate(a0, a1, b0, b1)
    lab.chart("real_snow", "Real data: London cholera deaths before and after one company moved to cleaner water (Snow 1855)", "epidemic year", "deaths per sub-district (geometric mean)")
    for year, t, c in ((1849, a0, b0), (1854, a1, b1)):
        lab.point("real_snow", "16 districts partly served by Lambeth (moved)", year, float(np.exp(t.mean())))
        lab.point("real_snow", "12 districts served by Southwark & Vauxhall only", year, float(np.exp(c.mean())))
    paired = (a1 - a0).mean() - (b1 - b0).mean()
    pse = float(np.sqrt(np.var(a1 - a0, ddof=1) / len(a0) + np.var(b1 - b0, ddof=1) / len(b0)))
    lab.metric("Cholera: change relative to comparison districts", 100.0 * (float(np.exp(est)) - 1.0), "%", f"did_estimate t = {est / se:.1f}; comparing each district with itself, t = {paired / pse:.1f}")
