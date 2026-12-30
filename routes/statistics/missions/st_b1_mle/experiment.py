import numpy as np
from stat_lab.real import load_quakes


def _trigamma(z):
    z = float(z)
    res = 0.0
    while z < 8.0:
        res += 1.0 / (z * z)
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return res + inv + 0.5 * inv2 + inv * inv2 * (
        1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - inv2 * 5.0 / 66.0)))
    )


def run(m, lab, shape=1.5):
    theta_true = 2.0
    ns = [20, 40, 80, 150, 300, 500]
    trials = 1000
    rng = np.random.default_rng(1922)

    lab.chart("var", f"Variance of shape estimator k-hat (true Gamma k={shape}, theta={theta_true})", "sample size n", "Var(k-hat)", logx=True, logy=True)
    lab.chart("eff", "Relative efficiency vs Cramér-Rao lower bound (CRLB / Var)", "sample size n", "efficiency (%)", logx=True, ref={"y": 100.0, "label": "CRLB"})

    tri_true = _trigamma(shape)
    results = {}
    for idx, n in enumerate(ns):
        lab.status(f"Simulating {trials} Gamma(k={shape}) samples of size n={n}", (idx + 0.5) / len(ns))
        samples = rng.gamma(shape=shape, scale=theta_true, size=(trials, n))
        k_mle = np.empty(trials, dtype=np.float64)
        for t in range(trials):
            k_hat, _, _ = m.gamma_mle(samples[t])
            k_mle[t] = k_hat
        means = np.mean(samples, axis=1)
        vars_ = np.var(samples, axis=1, ddof=1)
        k_mom = (means * means) / vars_

        fisher_true = n * np.array(
            [[tri_true, 1.0 / theta_true], [1.0 / theta_true, shape / (theta_true ** 2)]],
            dtype=np.float64,
        )
        crlb_var = float(m.cramer_rao_se(fisher_true)[0] ** 2)
        var_mle = float(np.var(k_mle, ddof=1))
        var_mom = float(np.var(k_mom, ddof=1))
        eff_mle = 100.0 * crlb_var / var_mle
        eff_mom = 100.0 * crlb_var / var_mom

        lab.point("var", "Cramér-Rao lower bound", n, crlb_var)
        lab.point("var", "Gamma MLE", n, var_mle)
        lab.point("var", "Method of Moments", n, var_mom)
        lab.point("eff", "Gamma MLE", n, eff_mle)
        lab.point("eff", "Method of Moments", n, eff_mom)
        results[n] = (crlb_var, var_mle, var_mom, eff_mle, eff_mom)

    # Quick Poisson MLE sanity benchmark
    pois_samples = rng.poisson(lam=4.0, size=(trials, 100))
    pois_lams = np.array([m.poisson_mle(s)["lam"] for s in pois_samples])
    pois_se_wald = m.poisson_mle(pois_samples[0])["se"]
    pois_se_emp = float(np.std(pois_lams, ddof=1))

    crlb300, vmle300, vmom300, emle300, emom300 = results[300]
    lab.metric("MLE efficiency (n=300)", emle300, "%", f"Var={vmle300:.4f} vs CRLB={crlb300:.4f}")
    lab.metric("MoM efficiency (n=300)", emom300, "%", f"Var={vmom300:.4f} ({vmom300/vmle300:.2f}x wider)")
    lab.metric("Poisson empirical SE (n=100)", pois_se_emp, "", f"Wald SE={pois_se_wald:.3f} (theory 0.200)")

    _real_data(m, lab)
    lab.answer("mle_eff", round(emle300, 1))
    lab.answer("mom_eff", round(emom300, 1))
    ok = emle300 >= 80.0 and vmle300 <= 0.70 * vmom300
    if shape >= 3.5:
        ok = emle300 >= 80.0 and vmle300 < vmom300
    lab.goal(ok, f"At n=300 (k={shape}): MLE efficiency {emle300:.1f}% vs MoM {emom300:.1f}% (MoM variance is {vmom300/vmle300:.2f}x MLE).")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    day, mag = load_quakes()
    big = day[mag >= 6.0]
    counts = np.bincount(np.floor(day).astype(np.int64), minlength=365)
    fit = m.poisson_mle(counts)
    lam = float(fit["lam"])
    lab.chart("real_quakes", "Real data: magnitude 5+ earthquakes per day in 2023", "earthquakes in a day", "number of days")
    pmf = np.exp(-lam)
    for k in range(0, 21):
        lab.point("real_quakes", "observed", k, int(np.sum(counts == k)))
        lab.point("real_quakes", "Poisson fit", k, 365.0 * float(pmf))
        pmf *= lam / (k + 1)
    gaps = np.maximum(np.diff(big), 1e-3)
    shape, scale, info = m.gamma_mle(gaps)
    se = float(m.cramer_rao_se(info)[0])
    lab.metric("Earthquakes: variance / mean of daily counts", float(np.var(counts) / np.mean(counts)), "", f"a Poisson process gives 1; fitted rate {lam:.2f} a day, busiest day {counts.max()}")
    lab.metric("Earthquakes: Gamma shape of M6+ waiting times", shape, "", f"± {se:.2f} standard error; memoryless waiting gives 1")
