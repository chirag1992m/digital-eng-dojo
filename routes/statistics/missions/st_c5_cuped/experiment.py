import numpy as np
from stat_lab.real import load_grades
from stat_lab.datasets import make_ab_with_pre_metric


def run(m, lab, rho=0.75):
    lab.chart("varred", "CUPED variance reduction vs pre-post correlation ρ",
              "correlation ρ", "variance reduction (%)")
    lab.chart("ess", "Effective sample-size multiplier (free traffic equivalent)",
              "correlation ρ", "effective sample-size multiplier (×)")
    lab.chart("power", f"Detection power at ρ = {rho} (200 A/B tests, n = 1,500/arm, lift = 0.30)",
              "method", "power (%)", kind="bar", ref={"y": 80.0, "label": "80% target"})

    rhos = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.90]
    max_theory_err = 0.0
    var_red_sel = 0.0
    ess_sel = 1.0

    lab.status("Sweeping pre-post correlation ρ = 0.0 .. 0.9", 0.30)
    for idx, r in enumerate(rhos):
        vrs = []
        mults = []
        for s in range(8):
            x, y, trt = make_ab_with_pre_metric(n_per_arm=2000, lift=0.35, rho=r, noise_sd=3.0, seed=100 * idx + s)
            _, se_raw, se_cup, vr, _, _ = m.cuped_ab_test(y[trt == 0], x[trt == 0], y[trt == 1], x[trt == 1])
            vrs.append(100.0 * vr)
            mults.append((se_raw / se_cup) ** 2)
        emp_vr = float(np.mean(vrs))
        emp_mult = float(np.mean(mults))
        th_vr = 100.0 * (r ** 2)
        th_mult = 1.0 / (1.0 - r ** 2)
        max_theory_err = max(max_theory_err, abs(emp_vr - th_vr))

        lab.point("varred", "Empirical CUPED", r, emp_vr)
        lab.point("varred", "Theory (ρ²)", r, th_vr)
        lab.point("ess", "Empirical (SE_raw / SE_cuped)²", r, emp_mult)
        lab.point("ess", "Theory 1 / (1 − ρ²)", r, th_mult)
        if abs(r - rho) < 1e-9:
            var_red_sel = emp_vr
            ess_sel = emp_mult

    # Power comparison across 200 simulated A/B tests at selected rho
    lab.status(f"Running 200 A/B power simulations at ρ = {rho}", 0.70)
    n_trials = 200
    raw_hits = 0
    cup_hits = 0
    spotlight = None
    for s in range(n_trials):
        x, y, trt = make_ab_with_pre_metric(n_per_arm=1500, lift=0.30, rho=rho, noise_sd=3.0, seed=5000 + s)
        lift, se_raw, se_cup, vr, p_raw, p_cup = m.cuped_ab_test(y[trt == 0], x[trt == 0], y[trt == 1], x[trt == 1])
        raw_hits += int(p_raw < 0.05)
        cup_hits += int(p_cup < 0.05)
        if spotlight is None and p_raw > 0.08 and p_cup < 0.01:
            spotlight = (s, lift, p_raw, p_cup, se_raw, se_cup)

    raw_pwr = 100.0 * raw_hits / n_trials
    cup_pwr = 100.0 * cup_hits / n_trials
    lab.bar("power", "Raw Welch t-test", raw_pwr)
    lab.bar("power", "CUPED adjusted", cup_pwr)

    lab.metric(f"Variance reduction (ρ={rho})", var_red_sel, "%", f"theory {100 * rho**2:.1f}%")
    lab.metric("Effective traffic multiplier", ess_sel, "×", f"theory {1.0 / (1.0 - rho**2):.2f}×")
    lab.metric("Raw Welch power", raw_pwr, "%", "n = 1,500/arm, lift = 0.30")
    lab.metric("CUPED power", cup_pwr, "%", f"+{cup_pwr - raw_pwr:.1f} pp gain on the same users")

    if spotlight is not None:
        s, lift, p_raw, p_cup, se_raw, se_cup = spotlight
        lab.text(
            "Spotlight single experiment (same users, same lift = 0.30)",
            f"Seed {s}: Raw t-test p = {p_raw:.4f} (SE = {se_raw:.4f}, missed!) -> "
            f"CUPED p = {p_cup:.4f} (SE = {se_cup:.4f}, lift = {lift:+.3f}, detected cleanly!).",
        )

    _real_data(m, lab)
    lab.answer("var_red", var_red_sel)
    lab.answer("ess_mult", ess_sel)
    pwr_ok = (cup_pwr > raw_pwr + 2.0) if rho >= 0.5 else (cup_pwr >= raw_pwr - 1.0)
    lab.goal(
        max_theory_err <= 4.0 and pwr_ok,
        f"Max deviation from ρ² across sweep is {max_theory_err:.2f} pp; CUPED power ({cup_pwr:.1f}%) beats raw ({raw_pwr:.1f}%) at ρ = {rho}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    lab.chart("real_grades", "Real data: variance of a grade experiment removed by CUPED (students split at random, no effect)", "covariate known before the experiment", "variance removed (%)", kind="bar")
    rng = np.random.default_rng(0)
    out = {}
    for subject, label in (("por", "Portuguese"), ("mat", "maths")):
        g1, g2, g3 = load_grades(subject)
        for x, when in ((g1, "first-period grade"), (g2, "second-period grade")):
            err = []
            for _ in range(150):
                t = rng.permutation(len(x)) < len(x) // 2
                lift, _, _, red, _, _ = m.cuped_ab_test(g3[~t], x[~t], g3[t], x[t])
                err.append((g3[t].mean() - g3[~t].mean(), lift, red))
            raw, adj = np.sqrt(np.mean(np.array(err)[:, :2] ** 2, axis=0))
            out[label, when] = (raw, adj, 100.0 * (1.0 - (adj / raw) ** 2))
            lab.bar("real_grades", f"{label}: {when}", out[label, when][2], "variance removed")
    raw, adj, red = out["Portuguese", "first-period grade"]
    lab.metric("Grades: typical error of the measured lift", adj, "points", f"{raw:.2f} without CUPED; like having {(raw / adj) ** 2:.1f}x as many students")
