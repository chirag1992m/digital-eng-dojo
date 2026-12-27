import numpy as np


def run(m, lab, true_d=0.25):
    sigma = 1.0
    alpha = 0.05
    n_req = m.required_sample_size(true_d, sigma, alpha=alpha, power=0.80)

    lab.chart("power", f"Power curve across sample size (true d = {true_d})", "users per arm (n)", "power (%)",
              ref={"y": 80.0, "label": "80% target"})
    lab.chart("typem", f"Gelman & Carlin Type M exaggeration ratio (|est| / d, given p < 0.05)",
              "users per arm (n)", "exaggeration factor (×)", ref={"y": 1.0, "label": "Unbiased (1×)"})
    lab.chart("outliers", "Power under 5% heavy-tailed outliers (d = 0.45, n = 60/arm)",
              "test", "power (%)", kind="bar")

    grid = sorted(set([20, 40, 80, 150, min(600, max(250, n_req)), 400]))
    rng = np.random.default_rng(101)
    n_trials = 500
    stats = {}

    lab.status("Simulating power, Type M, and Type S errors", 0.25)
    for n in grid:
        sigs = []
        wrong_sign = 0
        for _ in range(n_trials):
            trt = rng.normal(true_d, sigma, size=n)
            ctrl = rng.normal(0.0, sigma, size=n)
            _, _, p = m.welch_ttest(trt, ctrl)
            if p < alpha:
                est = float(np.mean(trt) - np.mean(ctrl))
                sigs.append(abs(est) / true_d)
                if est < 0.0:
                    wrong_sign += 1
        pwr = 100.0 * len(sigs) / n_trials
        type_m = float(np.mean(sigs)) if sigs else 1.0
        type_s = 100.0 * wrong_sign / len(sigs) if sigs else 0.0
        stats[n] = (pwr, type_m, type_s)
        lab.point("power", "Welch t-test", n, pwr)
        lab.point("typem", "Type M exaggeration", n, type_m)

    # Verify power right at n_req
    lab.status(f"Checking power at required sample size n = {n_req}", 0.55)
    hits_req = 0
    for _ in range(400):
        trt = rng.normal(true_d, sigma, size=n_req)
        ctrl = rng.normal(0.0, sigma, size=n_req)
        _, _, p = m.welch_ttest(trt, ctrl)
        hits_req += int(p < alpha)
    pwr_at_req = 100.0 * hits_req / 400

    # Compare Welch t vs Permutation vs Mann-Whitney under 5% symmetric heavy-tailed outliers
    lab.status("Comparing Welch t, permutation, and Mann-Whitney under outliers", 0.80)
    rng_out = np.random.default_rng(202)
    n_out, d_out, trials_out = 60, 0.45, 160
    w_hits = mw_hits = perm_hits = 0
    for k in range(trials_out):
        ctrl = rng_out.normal(0.0, 1.0, size=n_out)
        trt = rng_out.normal(d_out, 1.0, size=n_out)
        # Inject 5% extreme symmetric spikes (+/- 18) in both arms
        m_c = rng_out.random(n_out) < 0.05
        m_t = rng_out.random(n_out) < 0.05
        ctrl[m_c] += rng_out.choice([-18.0, 18.0], size=int(m_c.sum()))
        trt[m_t] += rng_out.choice([-18.0, 18.0], size=int(m_t.sum()))
        _, _, pw = m.welch_ttest(trt, ctrl)
        _, pmw = m.mann_whitney_u(trt, ctrl)
        pp = m.permutation_test(trt, ctrl, n_perm=199, seed=k)
        w_hits += int(pw < alpha)
        mw_hits += int(pmw < alpha)
        perm_hits += int(pp < alpha)

    w_pwr = 100.0 * w_hits / trials_out
    perm_pwr = 100.0 * perm_hits / trials_out
    mw_pwr = 100.0 * mw_hits / trials_out
    lab.bar("outliers", "Welch t-test", w_pwr)
    lab.bar("outliers", "Permutation (means)", perm_pwr)
    lab.bar("outliers", "Mann-Whitney U (ranks)", mw_pwr)

    pwr20, tm20, ts20 = stats[20]
    lab.metric("Required n per arm", n_req, "users", f"achieved {pwr_at_req:.1f}% power")
    lab.metric("Power at n = 20", pwr20, "%", f"Type S wrong-sign rate {ts20:.1f}%")
    lab.metric("Type M at n = 20", tm20, "×", "average |est|/d given p < 0.05")
    lab.metric("Outlier power: Welch vs MW", mw_pwr - w_pwr, "pp gain", f"MW {mw_pwr:.1f}% vs Welch {w_pwr:.1f}%")

    lab.answer("n_req", n_req)
    lab.answer("type_m", tm20)
    tm_ok = (tm20 > 2.2) if true_d <= 0.25 else (tm20 > 1.3)
    lab.goal(
        tm_ok and pwr_at_req >= 73.0 and mw_pwr > w_pwr + 15.0,
        f"Type M at n=20 is {tm20:.2f}×, power at n_req={n_req} is {pwr_at_req:.1f}%, and Mann-Whitney ({mw_pwr:.1f}%) beats Welch t ({w_pwr:.1f}%) under outliers.",
    )
