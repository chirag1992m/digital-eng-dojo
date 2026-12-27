import math
import numpy as np
from stat_lab.real import load_bank


def run(m, lab, looks=20):
    alpha = 0.05
    n_total = 1000
    batch = n_total // int(looks)
    K = int(looks)
    sigma2 = 2.0  # paired difference Y_trt - Y_ctrl variance (two unit-variance arms)
    tau2 = 0.04
    n_grid = np.arange(1, K + 1, dtype=np.float64) * batch
    obf_bounds = m.obrien_fleming_boundary(alpha, K)

    lab.chart("aa_fpr", f"A/A cumulative false-positive rate across {K} looks (400 null runs)",
              "look number", "cumulative false positives (%)", ref={"y": 5.0, "label": "Target α = 5%"})
    lab.chart("lift_pwr", f"Cumulative detection power under real lift Δ = 0.20 (200 runs)",
              "look number", "cumulative detections (%)", ref={"y": 80.0, "label": "80% power"})

    # 1) 400 A/A null experiments
    lab.status(f"Simulating 400 A/A experiments with {K} interim looks", 0.30)
    rng_null = np.random.default_rng(2017)
    n_null = 400
    naive_stop = np.full(n_null, K + 1, dtype=np.int64)
    obf_stop = np.full(n_null, K + 1, dtype=np.int64)
    msprt_stop = np.full(n_null, K + 1, dtype=np.int64)

    for r in range(n_null):
        batch_sums = rng_null.normal(0.0, math.sqrt(batch * sigma2), size=K)
        cum_sums = np.cumsum(batch_sums)
        p_msprt = m.msprt_pvalue(cum_sums, n_grid, sigma2, tau2=tau2)

        for k in range(K):
            n_k = n_grid[k]
            mean_diff = cum_sums[k] / n_k
            se_k = math.sqrt(sigma2 / n_k)
            z_k, p_k = m.fixed_horizon_z(mean_diff, se_k)
            if naive_stop[r] > K and p_k < alpha:
                naive_stop[r] = k + 1
            if obf_stop[r] > K and abs(z_k) >= obf_bounds[k]:
                obf_stop[r] = k + 1
            if msprt_stop[r] > K and p_msprt[k] <= alpha:
                msprt_stop[r] = k + 1

    for k in range(1, K + 1):
        lab.point("aa_fpr", "Naive peeking (p < 0.05)", k, 100.0 * float(np.mean(naive_stop <= k)))
        lab.point("aa_fpr", "O'Brien-Fleming", k, 100.0 * float(np.mean(obf_stop <= k)))
        lab.point("aa_fpr", "mSPRT (always-valid)", k, 100.0 * float(np.mean(msprt_stop <= k)))

    # 2) 200 real-lift experiments (Delta = 0.20)
    lab.status("Comparing early stopping speed under real treatment lift Δ = 0.20", 0.72)
    rng_alt = np.random.default_rng(303)
    n_alt = 200
    lift = 0.20
    obf_alt = np.full(n_alt, K + 1, dtype=np.int64)
    msprt_alt = np.full(n_alt, K + 1, dtype=np.int64)
    fixed_alt = 0

    for r in range(n_alt):
        batch_sums = rng_alt.normal(batch * lift, math.sqrt(batch * sigma2), size=K)
        cum_sums = np.cumsum(batch_sums)
        p_msprt = m.msprt_pvalue(cum_sums, n_grid, sigma2, tau2=tau2)
        for k in range(K):
            n_k = n_grid[k]
            z_k, p_k = m.fixed_horizon_z(cum_sums[k] / n_k, math.sqrt(sigma2 / n_k))
            if obf_alt[r] > K and abs(z_k) >= obf_bounds[k]:
                obf_alt[r] = k + 1
            if msprt_alt[r] > K and p_msprt[k] <= alpha:
                msprt_alt[r] = k + 1
            if k == K - 1 and p_k < alpha:
                fixed_alt += 1

    for k in range(1, K + 1):
        lab.point("lift_pwr", "O'Brien-Fleming", k, 100.0 * float(np.mean(obf_alt <= k)))
        lab.point("lift_pwr", "mSPRT (always-valid)", k, 100.0 * float(np.mean(msprt_alt <= k)))
        lab.point("lift_pwr", "Fixed horizon (final look)", k, 100.0 * fixed_alt / n_alt if k == K else 0.0)

    naive_fpr = 100.0 * float(np.mean(naive_stop <= K))
    obf_fpr = 100.0 * float(np.mean(obf_stop <= K))
    msprt_fpr = 100.0 * float(np.mean(msprt_stop <= K))
    obf_stop_mean = float(np.mean(np.minimum(obf_alt, K)))
    msprt_stop_mean = float(np.mean(np.minimum(msprt_alt, K)))
    msprt_pwr = 100.0 * float(np.mean(msprt_alt <= K))

    lab.metric("Naive peeking A/A FPR", naive_fpr, "%", f"across {K} looks (target ≤ 5%)")
    lab.metric("O'Brien-Fleming A/A FPR", obf_fpr, "%", f"avg stop look {obf_stop_mean:.1f}/{K} on Δ=0.20")
    lab.metric("mSPRT A/A FPR", msprt_fpr, "%", f"avg stop look {msprt_stop_mean:.1f}/{K} on Δ=0.20")
    lab.metric("mSPRT power (Δ = 0.20)", msprt_pwr, "%", f"vs fixed-horizon {100.0 * fixed_alt / n_alt:.1f}%")

    _real_data(m, lab)
    lab.answer("peeking_fpr", naive_fpr)
    lab.answer("msprt_fpr", msprt_fpr)
    lab.goal(
        naive_fpr > 10.0 and obf_fpr <= 5.0 and msprt_fpr <= 5.0 and msprt_pwr >= 75.0,
        f"Naive peeking hits {naive_fpr:.1f}% false positives; OBF ({obf_fpr:.1f}%) and mSPRT ({msprt_fpr:.1f}%) stay ≤ 5% while catching {msprt_pwr:.1f}% of real lifts.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    y, _ = load_bank()
    K, batch, reps = 14, 400, 400
    var = float(np.var(y))
    n = batch * np.arange(1, K + 1)
    z_obf = np.asarray(m.obrien_fleming_boundary(0.05, K))
    rng = np.random.default_rng(0)
    stop = {"peek at p < 0.05": np.zeros(K), "O'Brien-Fleming": np.zeros(K), "always-valid (mSPRT)": np.zeros(K)}
    for _ in range(reps):
        pick = y[rng.choice(len(y), size=2 * K * batch, replace=False)].reshape(2, K, batch).sum(axis=2)
        total = np.cumsum(pick[1] - pick[0]).astype(np.float64)
        zs = np.array([m.fixed_horizon_z(t / k, math.sqrt(2.0 * var / k)) for t, k in zip(total, n)])
        hits = (zs[:, 1] < 0.05, np.abs(zs[:, 0]) > z_obf, m.msprt_pvalue(total, n, 2.0 * var, tau2=0.0005) < 0.05)
        for name, h in zip(stop, hits):
            stop[name] += np.maximum.accumulate(h)
    lab.chart("real_bank", "Real data: 400 A/A tests replayed on 45,211 real sales calls, random arms, no effect", "look", "tests falsely declared (%)", ref={"y": 5.0, "label": "5%"})
    for name, v in stop.items():
        for k in range(K):
            lab.point("real_bank", name, k + 1, 100.0 * v[k] / reps)
    last = [100.0 * v[-1] / reps for v in stop.values()]
    lab.metric("Sales calls: false wins when peeking", last[0], "%", f"O'Brien-Fleming {last[1]:.1f}%, always-valid {last[2]:.1f}%, on 14 looks at real outcomes")
