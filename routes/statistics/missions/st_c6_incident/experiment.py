import pathlib
import numpy as np
from stat_lab.real import load_bank, load_grades
from engine.harness import load_module
from stat_lab.datasets import make_ab_with_pre_metric

CAUSE = "Daily peeking with fixed-horizon p-values inflates false positives"


def run(m, lab, days=14):
    days = int(days)
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_c6")

    lab.chart("fp", f"A/A cumulative false-positive ship rate across {days} daily looks (200 null tests)",
              "day", "A/A tests shipped (%)", ref={"y": 5.0, "label": "Target α = 5%"})
    lab.chart("cuped", "A/A CUPED lift error (60 null tests, mean(X) = 50, true lift = 0)",
              "metric", "error magnitude", kind="bar")
    lab.chart("srm", "SRM alarm check on a 52.5% / 47.5% corrupted split (α = 0.001)",
              "traffic size N", "SRM detected (1 = caught, 0 = missed)", kind="bar")

    # 1) Sequential daily peeking diagnostic
    lab.status(f"Running 200 A/A sequential tests over {days} days", 0.25)
    n_aa, per_day = 200, 100
    fp_final = {}
    for name, mod in (("this code", m), ("healthy platform", good)):
        rng = np.random.default_rng(2021)
        stop_days = np.full(n_aa, days + 1, dtype=np.int64)
        for r in range(n_aa):
            dc = [rng.normal(0.0, 1.0, size=per_day) for _ in range(days)]
            dt = [rng.normal(0.0, 1.0, size=per_day) for _ in range(days)]
            shipped, stop_day, _ = mod.run_sequential_decision(dc, dt, alpha=0.05)
            if shipped and stop_day is not None:
                stop_days[r] = int(stop_day)
        for d in range(1, days + 1):
            lab.point("fp", name, d, 100.0 * float(np.mean(stop_days <= d)))
        fp_final[name] = 100.0 * float(np.mean(stop_days <= days))

    # 2) CUPED A/A bias / RMSE diagnostic
    lab.status("Auditing CUPED lift calibration on 60 A/A datasets", 0.60)
    cuped_rmse = {}
    cuped_max = {}
    for name, mod in (("this code", m), ("healthy platform", good)):
        lifts = []
        for s in range(60):
            x, y, trt = make_ab_with_pre_metric(n_per_arm=500, lift=0.0, rho=0.75, noise_sd=3.0, seed=400 + s)
            lift, _ = mod.compute_cuped_lift(y[trt == 0], x[trt == 0], y[trt == 1], x[trt == 1])
            lifts.append(lift)
        arr = np.asarray(lifts, dtype=np.float64)
        cuped_rmse[name] = float(np.sqrt(np.mean(arr ** 2)))
        cuped_max[name] = float(np.max(np.abs(arr)))
        lab.bar("cuped", "A/A lift RMSE", cuped_rmse[name], series=name)
        lab.bar("cuped", "Max spurious |lift|", cuped_max[name], series=name)

    # 3) SRM guardrail diagnostic on 52.5 / 47.5 split across sample sizes
    lab.status("Auditing SRM guardrail across sample sizes", 0.85)
    srm_cases = [("N = 200 (105 vs 95)", 105, 95), ("N = 2,000 (1050 vs 950)", 1050, 950), ("N = 20,000 (10500 vs 9500)", 10_500, 9_500)]
    srm_20k = {}
    for name, mod in (("this code", m), ("healthy platform", good)):
        for label, nc, nt in srm_cases:
            healthy, p_val = mod.validate_experiment_health(nc, nt, alpha=0.001)
            caught = 0.0 if healthy else 1.0
            lab.bar("srm", label, caught, series=name)
            if nc == 10_500:
                srm_20k[name] = ("CAUGHT" if not healthy else "MISSED", p_val)

    lab.metric("This code A/A ship rate", fp_final["this code"], "%", f"healthy: {fp_final['healthy platform']:.1f}% (target ≤ 5%)")
    lab.metric("This code CUPED A/A RMSE", cuped_rmse["this code"], "", f"healthy: {cuped_rmse['healthy platform']:.3f} (max |lift| {cuped_max['this code']:.2f})")
    lab.metric("SRM at N = 20k (52.5/47.5)", srm_20k["this code"][0], "", f"reported p = {srm_20k['this code'][1]:.2e} (true χ² p = {srm_20k['healthy platform'][1]:.2e})")
    _real_data(m, lab)
    lab.answer("cause", CAUSE)


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_c6_real")
    y, _ = load_bank()
    y = (y - y.mean()) / y.std()
    g1, _, g3 = load_grades("por")
    lab.chart("real_bank", "Real data: 100 A/A tests on real sales calls, 14 daily looks, no effect", "pipeline", "shipped anyway (%)", kind="bar", ref={"y": 5.0, "label": "Target α = 5%"})
    ship, lift = {}, {}
    for name, mod in (("this code", m), ("healthy platform", good)):
        rng = np.random.default_rng(1)
        wins, lifts = 0, []
        for _ in range(100):
            arms = y[rng.choice(len(y), size=2 * 14 * 100, replace=False)].reshape(2, 14, 100)
            wins += bool(mod.run_sequential_decision(list(arms[0]), list(arms[1]), alpha=0.05)[0])
            t = rng.permutation(len(g1)) < len(g1) // 2
            lifts.append(mod.compute_cuped_lift(g3[~t], g1[~t], g3[t], g1[t])[0])
        ship[name], lift[name] = float(wins), float(np.sqrt(np.mean(np.square(lifts))))
        lab.bar("real_bank", name, ship[name], "A/A tests shipped")
    lab.metric("Sales calls: A/A ship rate (this code)", ship["this code"], "%", f"healthy = {ship['healthy platform']:.0f}%")
    lab.metric("School grades: CUPED error with no effect (this code)", lift["this code"], "points", f"healthy = {lift['healthy platform']:.2f}")
