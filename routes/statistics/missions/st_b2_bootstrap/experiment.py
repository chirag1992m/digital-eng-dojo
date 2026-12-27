import math
import numpy as np
from stat_lab.real import load_heart
from stat_lab.math_utils import norm_ppf


def _fast_mean(a):
    vals = a.tolist()
    return sum(vals) / len(vals)


def _fast_q75(a):
    s = sorted(a.tolist())
    pos = 0.75 * (len(s) - 1)
    lo = int(pos)
    return s[lo] + (pos - lo) * (s[lo + 1] - s[lo])


def run(m, lab, n=20):
    rng = np.random.default_rng(1979)
    trials = 250
    alpha = 0.05
    z = norm_ppf(1.0 - alpha / 2.0)

    # True parameters of LogNormal(mu=0, sigma=1)
    true_mean = math.exp(0.5)
    true_q75 = math.exp(norm_ppf(0.75))
    true_norm_var = 4.0

    lab.chart("cov_mean", f"Empirical 95% CI coverage for LogNormal mean (n={n}, {trials} trials)", "method", "coverage (%)", kind="bar", ref={"y": 95.0, "label": "nominal 95%"})
    lab.chart("cov_q75", f"Empirical 95% CI coverage for LogNormal 75th percentile (n={n})", "method", "coverage (%)", kind="bar", ref={"y": 95.0, "label": "nominal 95%"})
    lab.chart("jk", f"Jackknife bias correction on 1/n sample variance (Normal sigma^2=4, n={n})", "estimator", "mean estimate", kind="bar", ref={"y": true_norm_var, "label": "true variance"})

    cov_mean = {"Normal asymptotic": 0, "Basic bootstrap": 0, "Percentile bootstrap": 0, "Studentized bootstrap-t": 0}
    cov_q75 = {"Normal (boot SE)": 0, "Basic bootstrap": 0, "Percentile bootstrap": 0, "Studentized bootstrap-t": 0}

    lab.status(f"Running {trials} small-sample (n={n}) LogNormal coverage simulations", 0.1)
    for t in range(trials):
        if t == trials // 2:
            lab.status(f"Completed {t}/{trials} coverage trials", 0.55)
        x = rng.lognormal(0.0, 1.0, size=n)

        # --- Mean CIs ---
        xbar = _fast_mean(x)
        se_norm = float(np.std(x, ddof=1)) / math.sqrt(n)
        cov_mean["Normal asymptotic"] += int(xbar - z * se_norm <= true_mean <= xbar + z * se_norm)

        bm = m.bootstrap_samples(x, _fast_mean, n_boot=300, seed=1000 + t)
        lo, hi = m.basic_ci(xbar, bm, alpha)
        cov_mean["Basic bootstrap"] += int(lo <= true_mean <= hi)
        lo, hi = m.percentile_ci(bm, alpha)
        cov_mean["Percentile bootstrap"] += int(lo <= true_mean <= hi)
        lo, hi = m.studentized_ci(x, _fast_mean, n_boot=100, n_inner=25, alpha=alpha, seed=2000 + t)
        cov_mean["Studentized bootstrap-t"] += int(lo <= true_mean <= hi)

        # --- 75th percentile CIs ---
        qhat = _fast_q75(x)
        bq = m.bootstrap_samples(x, _fast_q75, n_boot=300, seed=3000 + t)
        se_q = float(np.std(bq, ddof=1))
        cov_q75["Normal (boot SE)"] += int(qhat - z * se_q <= true_q75 <= qhat + z * se_q)
        lo, hi = m.basic_ci(qhat, bq, alpha)
        cov_q75["Basic bootstrap"] += int(lo <= true_q75 <= hi)
        lo, hi = m.percentile_ci(bq, alpha)
        cov_q75["Percentile bootstrap"] += int(lo <= true_q75 <= hi)
        lo, hi = m.studentized_ci(x, _fast_q75, n_boot=80, n_inner=20, alpha=alpha, seed=4000 + t)
        cov_q75["Studentized bootstrap-t"] += int(lo <= true_q75 <= hi)

    # --- Jackknife bias correction on 1/n sample variance (Normal(0, 2^2)) ---
    lab.status("Evaluating jackknife bias correction on 1/n sample variance", 0.9)
    raw_vars = []
    jk_vars = []
    max_unbias_diff = 0.0
    for _ in range(400):
        xn = rng.normal(0.0, 2.0, size=n)
        jk = m.jackknife_bias_se(xn, lambda a: float(np.var(a, ddof=0)))
        raw_vars.append(jk["estimate"])
        jk_vars.append(jk["corrected"])
        max_unbias_diff = max(max_unbias_diff, abs(jk["corrected"] - float(np.var(xn, ddof=1))))

    for name, c in cov_mean.items():
        lab.bar("cov_mean", name, 100.0 * c / trials, "Mean CI")
    for name, c in cov_q75.items():
        lab.bar("cov_q75", name, 100.0 * c / trials, "75th percentile CI")

    mean_raw_var = float(np.mean(raw_vars))
    mean_jk_var = float(np.mean(jk_vars))
    lab.bar("jk", "Biased 1/n variance", mean_raw_var, "Variance")
    lab.bar("jk", "Jackknife-corrected", mean_jk_var, "Variance")

    norm_pct = 100.0 * cov_mean["Normal asymptotic"] / trials
    perc_pct = 100.0 * cov_mean["Percentile bootstrap"] / trials
    stud_pct = 100.0 * cov_mean["Studentized bootstrap-t"] / trials
    jk_err = abs(mean_jk_var - true_norm_var)
    raw_err = abs(mean_raw_var - true_norm_var)

    lab.metric("Normal CI coverage (mean)", norm_pct, "%", "nominal 95%")
    lab.metric("Percentile CI coverage (mean)", perc_pct, "%", "nominal 95%")
    lab.metric("Studentized-t coverage (mean)", stud_pct, "%", "nominal 95%")
    lab.metric("Jackknife-corrected var", mean_jk_var, "", f"biased 1/n: {mean_raw_var:.2f}, true: {true_norm_var:.2f}")

    _real_data(m, lab)
    lab.answer("norm_cov", round(norm_pct, 1))
    lab.answer("stud_cov", round(stud_pct, 1))
    ok = stud_pct > norm_pct + 4.0 and stud_pct > perc_pct + 3.0 and jk_err < raw_err and max_unbias_diff < 1e-9
    lab.goal(ok, f"Studentized-t covered {stud_pct:.1f}% vs percentile {perc_pct:.1f}% and normal {norm_pct:.1f}%; jackknife eliminated the 1/n variance bias.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    H = load_heart()
    x = H["serum_creatinine"][H["DEATH_EVENT"] == 1][:40]
    boot = m.bootstrap_samples(x, np.mean, n_boot=2000, seed=0)
    mean, se = float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))
    cis = {
        "normal formula": (mean - 1.96 * se, mean + 1.96 * se),
        "percentile": m.percentile_ci(boot),
        "basic": m.basic_ci(mean, boot),
        "studentized": m.studentized_ci(x, np.mean, n_boot=400, n_inner=40, seed=0),
    }
    lab.chart("real_heart", f"Real data: 95% interval for mean creatinine (40 patients who died, mean {mean:.2f} mg/dL)", "method", "distance from the mean (mg/dL)", kind="bar")
    for name, (lo, hi) in cis.items():
        lab.bar("real_heart", name, mean - lo, "reach below")
        lab.bar("real_heart", name, hi - mean, "reach above")
    lo, hi = cis["studentized"]
    jk = m.jackknife_bias_se(x, lambda a: float(np.std(a)))
    lab.metric("Creatinine: studentized reach above / below", (hi - mean) / (mean - lo), "x", f"interval {lo:.2f} to {hi:.2f}; percentile {cis['percentile'][0]:.2f} to {cis['percentile'][1]:.2f}")
    lab.metric("Creatinine SD: jackknife bias", jk["bias"], "mg/dL", f"{jk['estimate']:.2f} corrected to {jk['corrected']:.2f}")
