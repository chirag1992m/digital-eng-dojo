import math
import numpy as np
from stat_lab.real import load_bank, load_quakes


def run(m, lab, prior_strength=10):
    rng = np.random.default_rng(42)
    p_true = 0.65
    n_max = 200
    flips = (rng.random(n_max) < p_true).astype(np.int64)
    cum_k = np.concatenate([[0], np.cumsum(flips)])

    # Three priors: weak Beta(1,1), informative near 0.60, wrong/skeptical at 0.20
    priors = {
        "Weak prior Beta(1, 1)": (1.0, 1.0),
        f"Informative prior (0.60, n0={prior_strength})": (0.60 * prior_strength, 0.40 * prior_strength),
        f"Skeptical prior (0.20, n0={prior_strength})": (0.20 * prior_strength, 0.80 * prior_strength),
    }

    lab.status("Updating conjugate posteriors from n = 0 to 200 flips", 0.2)
    lab.chart("seq", "Sequential posterior mean vs running MLE", "flips (n)", "estimated probability",
              ref={"y": p_true, "label": "true p"})
    lab.chart("ci", "95% credible interval width as data accumulate", "flips (n)", "interval width (hi - lo)")

    checkpoints = [0, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]
    final_means = {}
    final_cis = {}
    for n in checkpoints:
        k = int(cum_k[n])
        if n > 0:
            lab.point("seq", "Running MLE (k / n)", n, k / n)
        for name, (a0, b0) in priors.items():
            _, _, mean, (lo, hi) = m.beta_binomial_update(a0, b0, k, n)
            lab.point("seq", name, n, mean)
            lab.point("ci", name, n, hi - lo)
            if n == n_max:
                final_means[name] = mean
                final_cis[name] = (lo, hi)

    # Also compute the reference skeptical prior at default prior_strength=10 for consistent metric reporting
    wrong_key = f"Skeptical prior (0.20, n0={prior_strength})"
    weak_key = "Weak prior Beta(1, 1)"
    wrong_mean = final_means[wrong_key]
    weak_mean = final_means[weak_key]
    mle_200 = float(cum_k[n_max] / n_max)

    # Part 2: Laplace's sunrise / zero-failure problem after 5/5 successes
    lab.status("Comparing posterior predictive vs plug-in MLE after 5/5 successes", 0.65)
    a_unif, b_unif, mean_5, ci_5 = m.beta_binomial_update(1.0, 1.0, 5, 5)
    a_skep, b_skep, _, _ = m.beta_binomial_update(0.20 * prior_strength, 0.80 * prior_strength, 5, 5)
    n_new = 10

    lab.chart("pred", "Next 10 requests after 5/5 successes: predictive distribution", "future successes (k)", "probability")
    p_all_10 = 0.0
    for k in range(n_new + 1):
        p_bb = m.beta_binomial_predictive(a_unif, b_unif, n_new, k)
        p_sk = m.beta_binomial_predictive(a_skep, b_skep, n_new, k)
        p_mle = 1.0 if k == n_new else 0.0
        lab.point("pred", "Posterior predictive (Beta(1,1))", k, p_bb)
        lab.point("pred", f"Posterior predictive (skeptical n0={prior_strength})", k, p_sk)
        lab.point("pred", "Plug-in MLE (p = 1.0)", k, p_mle)
        if k == n_new:
            p_all_10 = p_bb

    pred_fail_pct = 100.0 * (1.0 - p_all_10)

    # Quick Gamma-Poisson and Normal-Normal sanity showcase in metrics
    gp_counts = rng.poisson(4.5, size=25)
    _, _, gp_mean = m.gamma_poisson_update(2.0, 1.0, gp_counts)
    nn_obs = rng.normal(10.0, 3.0, size=20)
    nn_mu, nn_var = m.normal_normal_update(0.0, 4.0, nn_obs, 9.0)

    lab.metric("Skeptical posterior (n=200)", wrong_mean, "", f"started at 0.20, MLE = {mle_200:.3f}")
    lab.metric("Weak posterior (n=200)", weak_mean, "", f"95% CI [{final_cis[weak_key][0]:.3f}, {final_cis[weak_key][1]:.3f}]")
    lab.metric("Prior gap at n=200", abs(weak_mean - wrong_mean), "", f"n0 = {prior_strength}")
    lab.metric("P(≥1 failure in next 10)", pred_fail_pct, "%", "after 5/5 successes (plug-in MLE says 0%)")
    lab.metric("Gamma-Poisson post mean", gp_mean, "events/hr", "true rate 4.5, n = 25")
    lab.metric("Normal-Normal post mean", nn_mu, "", f"post SD = {math.sqrt(nn_var):.2f}, true mean 10.0")

    _real_data(m, lab)
    lab.answer("wrong_n200", wrong_mean)
    lab.answer("pred_fail", pred_fail_pct)
    gap = abs(weak_mean - wrong_mean)
    lab.goal(gap < 0.04 and pred_fail_pct > 50.0,
             f"At n=200 the skeptical and weak posteriors are {gap:.3f} apart, and P(≥1 failure | 5/5) = {pred_fail_pct:.1f}%.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    y, month = load_bank()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    overall = float(np.mean(y))
    truth = np.array([np.mean(y[month == k]) for k in range(12)])
    rng = np.random.default_rng(0)
    wins = np.array([[y[month == k][rng.permutation(int(np.sum(month == k)))[:20]].sum() for k in range(12)] for _ in range(40)])
    fits = {s: m.beta_binomial_update(20 * overall, 20 * (1.0 - overall), int(s), 20) for s in np.unique(wins)}
    post = np.vectorize(lambda s: fits[s][2])(wins)
    inside = np.array([[fits[s][3][0] <= truth[k] <= fits[s][3][1] for k, s in enumerate(row)] for row in wins])
    lab.chart("real_bank", "Real data: a bank's conversion rate each month, guessed from 20 random calls", "calendar month", "conversion rate (%)", kind="bar", ref={"y": 100.0 * overall, "label": "all calls"})
    for k in range(12):
        for label, v in (("20 calls, raw", wins[0, k] / 20), ("20 calls + prior", post[0, k]), ("whole month", truth[k])):
            lab.bar("real_bank", names[k], 100.0 * float(v), label)
    rms = lambda e: 100.0 * float(np.sqrt(np.mean(np.square(e))))
    quiet = truth < 0.25
    lab.metric("Sales calls: posterior error, 8 ordinary months", rms((post - truth)[:, quiet]), "pp", f"raw rate {rms((wins / 20 - truth)[:, quiet]):.1f} pp; 95% intervals cover {100 * inside[:, quiet].mean():.0f}%")
    lab.metric("Sales calls: posterior error, 4 unusual months", rms((post - truth)[:, ~quiet]), "pp", f"raw rate {rms((wins / 20 - truth)[:, ~quiet]):.1f} pp; 95% intervals cover {100 * inside[:, ~quiet].mean():.0f}%")
    day, mag = load_quakes()
    big = np.bincount((day[mag >= 7.0] // 30.5).astype(np.int64), minlength=12)[:12]
    lab.metric("Magnitude 7+ earthquakes: posterior rate after 6 months", m.gamma_poisson_update(1.0, 1.0, big[:6])[2], "per month", f"the next 6 months averaged {np.mean(big[6:]):.2f}")
