import math
import numpy as np
from stat_lab.real import load_quakes


def _naive_variance(x):
    n = len(x)
    s1 = float(np.sum(x))
    s2 = float(np.sum(x * x))
    return (s2 - (s1 * s1) / n) / (n - 1)


def _eval_estimators(m, contamination, n=150, trials=250, seed=123):
    rng = np.random.default_rng(seed)
    mu_true, sd_base, sd_out = 50.0, 5.0, 1000.0
    errs = {"Sample mean": [], "10% trimmed mean": [], "Median-of-means (11)": []}
    for _ in range(trials):
        x = rng.normal(mu_true, sd_base, size=n)
        k = int(round(contamination * n))
        if k > 0:
            idx = rng.choice(n, size=k, replace=False)
            x[idx] = rng.normal(mu_true, sd_out, size=k)
        errs["Sample mean"].append(float(np.mean(x)) - mu_true)
        errs["10% trimmed mean"].append(float(m.trimmed_mean(x, proportion=0.1)) - mu_true)
        errs["Median-of-means (11)"].append(float(m.median_of_means(x, num_blocks=11)) - mu_true)
    return {k: math.sqrt(float(np.mean(np.square(v)))) for k, v in errs.items()}


def run(m, lab, contamination=0.02):
    lab.status("Benchmarking floating-point cancellation on shifted streams", 0.15)
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 2.0, size=1000)
    true_var = float(np.var(base, ddof=1))

    lab.chart(
        "cancel",
        "Variance absolute error on offset + N(0, 4) stream",
        "offset magnitude",
        "|estimated var - true var|",
        logx=True,
        logy=True,
    )
    offsets = [1e0, 1e2, 1e4, 1e6, 1e7, 1e8, 1e9]
    naive_err_1e9, welford_err_1e9 = 0.0, 0.0
    naive_var_1e9, welford_var_1e9 = 0.0, 0.0
    for off in offsets:
        stream = off + base
        nv = _naive_variance(stream)
        ws = m.WelfordStats()
        ws.update_batch(stream)
        wv = ws.variance(ddof=1)
        ne = max(1e-15, abs(nv - true_var))
        we = max(1e-15, abs(wv - true_var))
        lab.point("cancel", "Naive sum(x^2) - n*mean^2", off, ne)
        lab.point("cancel", "Welford streaming", off, we)
        if off == 1e9:
            naive_err_1e9, welford_err_1e9 = abs(nv - true_var), abs(wv - true_var)
            naive_var_1e9, welford_var_1e9 = nv, wv

    lab.status("Simulating contaminated latency streams across outlier rates", 0.55)
    lab.chart(
        "robust_sweep",
        "Location estimator RMSE vs outlier contamination rate (n = 150)",
        "contamination rate (%)",
        "RMSE (ms)",
    )
    rates = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
    active_res = None
    for c in rates:
        res = _eval_estimators(m, c, n=150, trials=250, seed=123)
        for name, rmse in res.items():
            lab.point("robust_sweep", name, 100.0 * c, rmse)
        if abs(c - contamination) < 1e-9:
            active_res = res
    if active_res is None:
        active_res = _eval_estimators(m, contamination, n=150, trials=250, seed=123)

    lab.status("Checking heavy-tailed Student-t(df=1.8) streams", 0.85)
    rng_t = np.random.default_rng(99)
    t_errs = {"Sample mean": [], "10% trimmed mean": [], "Median-of-means (11)": []}
    for _ in range(250):
        x = 50.0 + 5.0 * rng_t.standard_t(df=1.8, size=150)
        t_errs["Sample mean"].append(float(np.mean(x)) - 50.0)
        t_errs["10% trimmed mean"].append(float(m.trimmed_mean(x, proportion=0.1)) - 50.0)
        t_errs["Median-of-means (11)"].append(float(m.median_of_means(x, num_blocks=11)) - 50.0)
    t_rmse = {k: math.sqrt(float(np.mean(np.square(v)))) for k, v in t_errs.items()}

    lab.chart(
        "heavy_bar",
        f"Estimator RMSE at {100 * contamination:.1f}% contamination vs Student-t(df=1.8)",
        "scenario",
        "RMSE (ms)",
        kind="bar",
    )
    for name in ("Sample mean", "10% trimmed mean", "Median-of-means (11)"):
        lab.bar("heavy_bar", f"{100 * contamination:.1f}% outlier stream", active_res[name], name)
        lab.bar("heavy_bar", "Student-t (df=1.8)", t_rmse[name], name)

    lab.metric("Naive var at 1e9 offset", naive_var_1e9, "", f"true = {true_var:.4f}")
    lab.metric("Welford var at 1e9 offset", welford_var_1e9, "", f"abs error = {welford_err_1e9:.2e}")
    lab.metric("Sample mean RMSE", active_res["Sample mean"], "ms", f"at {100 * contamination:.1f}% contamination")
    lab.metric("10% trimmed mean RMSE", active_res["10% trimmed mean"], "ms")
    lab.metric("Median-of-means RMSE", active_res["Median-of-means (11)"], "ms")

    _real_data(m, lab)
    lab.answer("mean_rmse", active_res["Sample mean"])
    lab.answer("mom_rmse", active_res["Median-of-means (11)"])

    bench = _eval_estimators(m, 0.02, n=150, trials=250, seed=123)
    ok = (
        welford_err_1e9 < 1e-6
        and naive_err_1e9 > 1.0
        and bench["Sample mean"] / max(bench["Median-of-means (11)"], 1e-9) > 10.0
        and bench["Sample mean"] / max(bench["10% trimmed mean"], 1e-9) > 10.0
    )
    lab.goal(
        ok,
        f"Welford error at 1e9 = {welford_err_1e9:.2e} (naive {naive_err_1e9:.1f}); at 2% contamination MoM cuts RMSE {bench['Sample mean'] / bench['Median-of-means (11)']:.1f}x.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    day, mag = load_quakes()
    energy = 10.0 ** (1.5 * (mag - 7.0))
    lab.chart("real_quakes", f"Real data: average energy of the {len(mag)} magnitude 5+ earthquakes of 2023, as they arrived", "earthquakes seen", "mean energy (one magnitude 7 = 1)")
    w = m.WelfordStats()
    for i, e in enumerate(energy, start=1):
        w.update(float(e))
        if i % 40 == 0 or i == len(energy):
            seen = energy[:i]
            lab.point("real_quakes", "running mean (Welford)", i, float(w.mean))
            lab.point("real_quakes", "median of means (11 blocks)", i, m.median_of_means(seen, num_blocks=11))
            lab.point("real_quakes", "10% trimmed mean", i, m.trimmed_mean(seen, 0.1))
    top = 100.0 * float(np.sort(energy)[-2:].sum() / energy.sum())
    lab.metric("Earthquakes: energy from the largest two", top, "%", f"mean {w.mean:.4f}, median {np.median(energy):.4f}, excess kurtosis {w.kurtosis():.0f}")
