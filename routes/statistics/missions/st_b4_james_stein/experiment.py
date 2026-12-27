import numpy as np
from stat_lab.datasets import make_efron_morris_baseball


def run(m, lab, signal_sd=1.0):
    # --- Part A: Classic Efron & Morris (1975) 18 MLB players ---
    lab.status("Evaluating Efron-Morris 1975 MLB 18-player batting averages", 0.15)
    y_early, y_rest, n_ab = make_efron_morris_baseball()
    hits = np.round(y_early * n_ab)
    trials = np.full(len(hits), float(n_ab))
    y_bar = float(np.mean(y_early))
    sigma2 = y_bar * (1.0 - y_bar) / n_ab

    js_mlb = m.james_stein_grand_mean(y_early, sigma2)
    eb_mlb = m.empirical_bayes_binomial(hits, trials)
    eb_est = eb_mlb["posterior_mean"]

    mse_mle = float(np.mean((y_early - y_rest) ** 2))
    mse_js = float(np.mean((js_mlb - y_rest) ** 2))
    mse_eb = float(np.mean((eb_est - y_rest) ** 2))
    mlb_red = 100.0 * (1.0 - mse_js / mse_mle)

    lab.chart("mlb_mse", "Efron-Morris 1975 MLB (18 players): Rest-of-season prediction MSE", "estimator", "MSE (x 10^-3)", kind="bar")
    lab.bar("mlb_mse", "Raw MLE (first 45 AB)", mse_mle * 1000.0, "MSE")
    lab.bar("mlb_mse", "James-Stein (grand mean)", mse_js * 1000.0, "MSE")
    lab.bar("mlb_mse", "Empirical Bayes (Beta-Bin)", mse_eb * 1000.0, "MSE")

    lab.chart("mlb_players", "Shrinkage on the 18 MLB players (sorted by early average)", "player rank (1 = highest early avg)", "batting average")
    for idx in range(len(y_early)):
        lab.point("mlb_players", "Early 45 AB (MLE)", idx + 1, float(y_early[idx]))
        lab.point("mlb_players", "James-Stein", idx + 1, float(js_mlb[idx]))
        lab.point("mlb_players", "True rest-of-season", idx + 1, float(y_rest[idx]))

    # --- Part B: Monte Carlo Stein's Paradox sweep across dimension k ---
    lab.status(f"Running Monte Carlo Stein's paradox sweep (signal_sd={signal_sd})", 0.5)
    rng = np.random.default_rng(1961)
    ks = [1, 2, 3, 4, 6, 10, 16, 24, 30]
    trials_mc = 1200
    noise_var = 1.0

    lab.chart("mc_dim", f"Per-coordinate MSE vs dimension k (signal_sd={signal_sd}, noise_sd=1.0)", "dimension k", "mean squared error per coordinate", ref={"y": 1.0, "label": "MLE risk"})

    js_wins_all_ge3 = True
    k10_red = 0.0
    for k in ks:
        theta = rng.normal(0.0, signal_sd, size=(trials_mc, k))
        y = theta + rng.normal(0.0, np.sqrt(noise_var), size=(trials_mc, k))
        sq_mle = 0.0
        sq_js = 0.0
        for t in range(trials_mc):
            est = m.james_stein(y[t], noise_var)
            sq_mle += float(np.mean((y[t] - theta[t]) ** 2))
            sq_js += float(np.mean((est - theta[t]) ** 2))
        risk_mle = sq_mle / trials_mc
        risk_js = sq_js / trials_mc
        lab.point("mc_dim", "MLE (y)", k, risk_mle)
        lab.point("mc_dim", "James-Stein", k, risk_js)
        if k >= 3 and risk_js >= risk_mle:
            js_wins_all_ge3 = False
        if k == 10:
            k10_red = 100.0 * (1.0 - risk_js / risk_mle)

    lab.metric("MLB MSE reduction (JS)", mlb_red, "%", f"MLE {mse_mle*1e3:.2f} -> JS {mse_js*1e3:.2f} (x10^-3)")
    lab.metric("MLB Empirical Bayes MSE", mse_eb * 1e3, "x10^-3", f"Beta({eb_mlb['alpha']:.1f}, {eb_mlb['beta']:.1f})")
    lab.metric("MC k=10 MSE reduction", k10_red, "%", f"signal_sd = {signal_sd}")

    lab.answer("mlb_reduction", round(mlb_red, 1))
    lab.answer("mc_k10_reduction", round(k10_red, 1))
    lab.goal(mlb_red >= 50.0 and js_wins_all_ge3, f"MLB MSE cut by {mlb_red:.1f}% (EB: {100*(1-mse_eb/mse_mle):.1f}%), and James-Stein beat MLE for all k >= 3.")
