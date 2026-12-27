import numpy as np
from stat_lab.math_utils import norm_sf


def run(m, lab, n_signals=15):
    M = 100
    M1 = int(n_signals)
    M0 = M - M1
    alpha = 0.05
    n_trials = 100
    mu_sig = 3.1

    lab.chart("rates", f"Screening M = {M} tests ({M1} real signals, {M0} nulls) over {n_trials} trials",
              "method", "rate (%)", kind="bar", ref={"y": 5.0, "label": "Target 5%"})
    lab.chart("bh_line", "Single-trial sorted p-values vs BH step-up line (i/M)·q (first 30 ranks)",
              "sorted rank i", "p-value")

    rng = np.random.default_rng(1995)
    methods = ("Uncorrected", "Bonferroni", "Holm", "Benjamini-Hochberg")
    fdp_sum = {k: 0.0 for k in methods}
    fwer_sum = {k: 0.0 for k in methods}
    pwr_sum = {k: 0.0 for k in methods}
    sample_p_sorted = None

    lab.status("Running 100 screening trials across all 4 procedures", 0.35)
    is_signal = np.zeros(M, dtype=bool)
    is_signal[:M1] = True

    for t in range(n_trials):
        means = np.where(is_signal, mu_sig, 0.0)
        z = rng.normal(means, 1.0)
        pvals = 2.0 * norm_sf(np.abs(z))
        # Shuffle order every trial so index-order preservation is exercised
        perm = rng.permutation(M)
        pvals = pvals[perm]
        sig_mask = is_signal[perm]

        if t == 0:
            sample_p_sorted = np.sort(pvals)

        rej_map = {
            "Uncorrected": pvals <= alpha,
            "Bonferroni": m.bonferroni(pvals, alpha=alpha)[0],
            "Holm": m.holm_bonferroni(pvals, alpha=alpha)[0],
            "Benjamini-Hochberg": m.benjamini_hochberg(pvals, q=alpha)[0],
        }
        for name, rej in rej_map.items():
            total_rej = int(np.sum(rej))
            false_disc = int(np.sum(rej & (~sig_mask)))
            true_disc = int(np.sum(rej & sig_mask))
            fdp_sum[name] += (false_disc / total_rej) if total_rej > 0 else 0.0
            fwer_sum[name] += 1.0 if false_disc > 0 else 0.0
            pwr_sum[name] += (true_disc / M1) if M1 > 0 else 0.0

    lab.status("Plotting BH threshold geometry and summary rates", 0.85)
    fdr = {k: 100.0 * fdp_sum[k] / n_trials for k in methods}
    fwer = {k: 100.0 * fwer_sum[k] / n_trials for k in methods}
    pwr = {k: 100.0 * pwr_sum[k] / n_trials for k in methods}

    for name in methods:
        lab.bar("rates", name, fdr[name], series="FDR (mean FDP %)")
        lab.bar("rates", name, fwer[name], series="FWER (%)")
        if M1 > 0:
            lab.bar("rates", name, pwr[name], series="Power (TDR %)")

    k_show = 30
    for i in range(1, k_show + 1):
        lab.point("bh_line", "Sorted p_(i)", i, float(sample_p_sorted[i - 1]))
        lab.point("bh_line", "BH line (i/M)·q", i, (i / M) * alpha)
        lab.point("bh_line", "Bonferroni α/M", i, alpha / M)

    lab.metric("Uncorrected FWER", fwer["Uncorrected"], "%", f"mean FDP {fdr['Uncorrected']:.1f}%")
    lab.metric("Bonferroni power", pwr["Bonferroni"], "%", f"FWER {fwer['Bonferroni']:.1f}%, FDR {fdr['Bonferroni']:.1f}%")
    lab.metric("Holm power", pwr["Holm"], "%", f"FWER {fwer['Holm']:.1f}%, FDR {fdr['Holm']:.1f}%")
    lab.metric("BH power", pwr["Benjamini-Hochberg"], "%", f"FDR {fdr['Benjamini-Hochberg']:.1f}%, FWER {fwer['Benjamini-Hochberg']:.1f}%")

    lab.answer("uncorr_fwer", fwer["Uncorrected"])
    lab.answer("bh_power", pwr["Benjamini-Hochberg"])

    if M1 == 0:
        ok = fdr["Benjamini-Hochberg"] <= 10.0 and fwer["Bonferroni"] <= 10.0 and fwer["Holm"] <= 10.0
        msg = f"Under the global null (0 signals), BH FDR/FWER is {fdr['Benjamini-Hochberg']:.1f}% and Holm FWER is {fwer['Holm']:.1f}%."
    else:
        ok = (
            fdr["Benjamini-Hochberg"] <= 7.5
            and fwer["Bonferroni"] <= 10.0
            and fwer["Holm"] <= 10.0
            and pwr["Benjamini-Hochberg"] >= pwr["Bonferroni"] + 15.0
        )
        msg = (
            f"BH holds FDR at {fdr['Benjamini-Hochberg']:.1f}% with {pwr['Benjamini-Hochberg']:.1f}% power "
            f"(+{pwr['Benjamini-Hochberg'] - pwr['Bonferroni']:.1f} pp over Bonferroni); Holm FWER is {fwer['Holm']:.1f}%."
        )
    lab.goal(ok, msg)
