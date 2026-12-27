import pathlib
import numpy as np
from engine.harness import load_module

CAUSE = "estimate_ppv weights false positives by prior instead of (1 - prior), ignoring the base rate"


def run(m, lab, base_rate=0.01):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_a6")
    sens, spec = 0.95, 0.95

    lab.status("Diagnosing fraud PPV across base rates", 0.2)
    lab.chart(
        "ppv_curve",
        "Reported fraud alert precision (PPV) vs true base rate (95% sens, 95% spec)",
        "true fraud base rate (%)",
        "reported PPV (%)",
        logx=True,
    )
    rates = np.geomspace(0.001, 0.20, 24)
    for r in rates:
        lab.point("ppv_curve", "this code", 100.0 * float(r), 100.0 * float(m.estimate_ppv(float(r), sens, spec)))
        lab.point("ppv_curve", "healthy pipeline", 100.0 * float(r), 100.0 * float(good.estimate_ppv(float(r), sens, spec)))

    lab.status("Diagnosing streaming variance across offset scales", 0.55)
    rng = np.random.default_rng(17)
    base = rng.normal(0.0, 1.0, size=1000)
    true_var = float(np.var(base, ddof=1))

    lab.chart(
        "var_drift",
        "Estimated variance on offset + N(0, 1) telemetry stream",
        "offset magnitude",
        "estimated variance",
        logx=True,
        ref={"y": true_var, "label": "true variance"},
    )
    offsets = [1e0, 1e2, 1e4, 1e6, 1e7, 1e8, 1e9]
    var_this_1e9, var_good_1e9 = 0.0, 0.0
    for off in offsets:
        stream = off + base
        vm = float(m.streaming_variance(stream))
        vg = float(good.streaming_variance(stream))
        lab.point("var_drift", "this code", off, vm)
        lab.point("var_drift", "healthy pipeline", off, vg)
        if off == 1e9:
            var_this_1e9, var_good_1e9 = vm, vg

    lab.status("Diagnosing segment aggregation on checkout conversion", 0.85)
    seg_names = ["Mobile organic (100k)", "Paid social (50k)", "Email VIP (1k)", "Partner promo (500)"]
    conversions = np.array([1200, 800, 180, 140], dtype=np.float64)
    visits = np.array([100_000, 50_000, 1_000, 500], dtype=np.float64)
    kpi_this = 100.0 * float(m.overall_conversion_rate(conversions, visits))
    kpi_good = 100.0 * float(good.overall_conversion_rate(conversions, visits))

    lab.chart(
        "kpi_bar",
        "Segment conversion rates vs reported aggregate KPI",
        "segment",
        "conversion rate (%)",
        kind="bar",
    )
    for name, c, v in zip(seg_names, conversions, visits):
        rate = 100.0 * float(c / v)
        lab.bar("kpi_bar", name, rate, "segment actual")
    lab.bar("kpi_bar", "OVERALL KPI", kpi_this, "this code")
    lab.bar("kpi_bar", "OVERALL KPI", kpi_good, "healthy pipeline")

    ppv_this = 100.0 * float(m.estimate_ppv(base_rate, sens, spec))
    ppv_good = 100.0 * float(good.estimate_ppv(base_rate, sens, spec))

    lab.metric("Fraud PPV (this code)", ppv_this, "%", f"at {100 * base_rate:.2f}% base rate")
    lab.metric("Fraud PPV (healthy)", ppv_good, "%", f"gap = {ppv_this - ppv_good:+.1f} pp")
    lab.metric("1e9-shifted var (this code)", var_this_1e9, "", f"healthy = {var_good_1e9:.4f}")
    lab.metric("Overall conversion (this code)", kpi_this, "%", f"healthy = {kpi_good:.2f}%")

    lab.answer("cause", CAUSE)
