import math
import pathlib
import numpy as np
from engine.harness import load_module

CAUSE = "Individual observations were resampled i.i.d. instead of resampling whole clusters"


def run(m, lab, obs_per_cluster=10):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy")

    n_clusters = 30
    trials_cluster = 240
    trials_small = 400
    cids = np.repeat(np.arange(n_clusters), obs_per_cluster)

    lab.chart(
        "cluster_cov",
        f"Running empirical 95% CI coverage ({n_clusters} clusters x {obs_per_cluster} rows)",
        "simulated experiments",
        "coverage (%)",
        ref={"y": 95.0, "label": "nominal 95%"},
    )
    lab.chart(
        "diagnostics",
        "All three pipeline checks: this code vs healthy reference",
        "diagnostic",
        "score (%)",
        kind="bar",
        ref={"y": 95.0, "label": "target"},
    )

    # Pre-generate deterministic datasets so both modules see identical data
    rng = np.random.default_rng(2019)
    cluster_datasets = [
        np.repeat(rng.normal(0.0, 1.0, size=n_clusters), obs_per_cluster)
        + rng.normal(0.0, 1.05, size=n_clusters * obs_per_cluster)
        for _ in range(trials_cluster)
    ]
    small_datasets = [rng.normal(0.0, 1.0, size=8) for _ in range(trials_small)]
    se_sample = rng.normal(10.0, 3.0, size=40)
    analytic_se = float(np.std(se_sample, ddof=0) / math.sqrt(len(se_sample)))

    summary = {}
    for name, mod in (("this code", m), ("healthy reference", good)):
        lab.status(f"Evaluating pipeline: {name}")
        hits_c = 0
        widths_c = []
        for t, vals in enumerate(cluster_datasets):
            lo, hi = mod.cluster_bootstrap_ci(vals, cids, n_boot=220, alpha=0.05, seed=t)
            hits_c += int(lo <= 0.0 <= hi)
            widths_c.append(hi - lo)
            if (t + 1) % 20 == 0:
                lab.point("cluster_cov", name, t + 1, 100.0 * hits_c / (t + 1))

        hits_s = 0
        for arr in small_datasets:
            lo, hi = mod.small_sample_ci(arr, alpha=0.05)
            hits_s += int(lo <= 0.0 <= hi)

        boot_se = float(mod.bootstrap_mean_se(se_sample, n_boot=400, seed=0))
        se_ratio = 100.0 * boot_se / analytic_se

        cov_c = 100.0 * hits_c / trials_cluster
        cov_s = 100.0 * hits_s / trials_small
        avg_w = float(np.mean(widths_c))
        summary[name] = (cov_c, cov_s, se_ratio, avg_w)

        lab.bar("diagnostics", "Clustered 95% CI coverage", cov_c, name)
        lab.bar("diagnostics", "Small-sample (n=8) coverage", cov_s, name)
        lab.bar("diagnostics", "Bootstrap SE / Analytic SE", se_ratio, name)

    cur_c, cur_s, cur_se, cur_w = summary["this code"]
    ref_c, ref_s, ref_se, ref_w = summary["healthy reference"]

    lab.metric("Clustered CI coverage", cur_c, "%", f"healthy: {ref_c:.1f}% (avg width {cur_w:.2f} vs {ref_w:.2f})")
    lab.metric("Small-sample (n=8) coverage", cur_s, "%", f"healthy: {ref_s:.1f}% (nominal 95%)")
    lab.metric("Bootstrap SE / Analytic SE", cur_se, "%", f"healthy: {ref_se:.1f}% (ideal 100%)")
    lab.answer("cause", CAUSE)
