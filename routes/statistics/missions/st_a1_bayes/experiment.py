import math
import numpy as np


def run(m, lab, prevalence=0.005):
    sens, fpr = 0.99, 0.01
    lr_pos = sens / fpr
    lr_neg = (1.0 - sens) / (1.0 - fpr)

    lab.status("Evaluating diagnostic PPV across prevalences", 0.2)
    lab.chart(
        "ppv_prev",
        "Positive predictive value vs disease prevalence (99% sens / 1% FPR)",
        "prevalence (%)",
        "posterior P(disease | +) (%)",
        logx=True,
        ref={"y": 50.0, "label": "50% coin-flip threshold"},
    )
    prevs = np.geomspace(0.001, 0.30, 32)
    for pv in prevs:
        p1 = 100.0 * float(m.posterior(float(pv), sens, fpr))
        p2 = 100.0 * float(m.log_odds_update(float(pv), [lr_pos, lr_pos]))
        p_noisy = 100.0 * float(m.posterior(float(pv), sens, 0.05))
        lab.point("ppv_prev", "1 positive test (1% FPR)", 100.0 * pv, p1)
        lab.point("ppv_prev", "2 independent positives (1% FPR)", 100.0 * pv, p2)
        lab.point("ppv_prev", "1 positive test (5% FPR)", 100.0 * pv, p_noisy)

    lab.status("Running sequential log-odds updating", 0.55)
    lab.chart(
        "seq",
        "Sequential independent positive tests (log-odds updating)",
        "consecutive positive tests",
        "posterior probability (%)",
    )
    for pv, label in ((0.001, "0.1% prevalence"), (0.005, "0.5% prevalence"), (0.05, "5.0% prevalence")):
        for k in range(5):
            prob = 100.0 * float(m.log_odds_update(pv, [lr_pos] * k))
            lab.point("seq", label, k, prob)

    lab.status("Updating discrete hypothesis grid via logsumexp", 0.85)
    # 5 candidate conversion-rate models tested against 350 observations (35 successes)
    rates = np.array([0.02, 0.05, 0.10, 0.15, 0.25])
    priors = np.full(len(rates), 1.0 / len(rates))
    # Likelihoods are ~1e-50..1e-110, testing log-space stability
    k_obs, n_obs = 35, 350
    liks = np.array([(r ** k_obs) * ((1.0 - r) ** (n_obs - k_obs)) for r in rates])
    grid_post = m.bayes_grid(priors, liks)

    lab.chart("grid", "Discrete hypothesis grid posterior (35 hits in 350 trials)", "hypothesis p", "posterior probability", kind="bar")
    for r, pr, po in zip(rates, priors, grid_post):
        lab.bar("grid", f"p = {r:.2f}", float(pr), "prior")
        lab.bar("grid", f"p = {r:.2f}", float(po), "posterior")

    ppv1 = 100.0 * float(m.posterior(prevalence, sens, fpr))
    ppv2 = 100.0 * float(m.log_odds_update(prevalence, [lr_pos, lr_pos]))
    ppv_pos_neg = 100.0 * float(m.log_odds_update(prevalence, [lr_pos, lr_neg]))

    lab.metric("PPV after 1 positive", ppv1, "%", f"at {100 * prevalence:.2f}% prevalence")
    lab.metric("PPV after 2 positives", ppv2, "%", f"LR+ = {lr_pos:.0f} applied twice")
    lab.metric("After 1 pos + 1 neg", ppv_pos_neg, "%", "cancels back to prior")
    lab.metric("Grid MAP hypothesis", float(rates[int(np.argmax(grid_post))]), "", f"posterior mass {float(np.max(grid_post)):.3f}")

    lab.answer("ppv1", ppv1)
    lab.answer("ppv2", ppv2)

    bench1 = 100.0 * float(m.posterior(0.005, sens, fpr))
    bench2 = 100.0 * float(m.log_odds_update(0.005, [lr_pos, lr_pos]))
    grid_ok = bool(np.all(np.isfinite(grid_post)) and abs(float(np.sum(grid_post)) - 1.0) < 1e-9 and int(np.argmax(grid_post)) == 2)
    ok = bench1 < 40.0 and bench2 > 95.0 and grid_ok
    lab.goal(ok, f"At 0.5% prevalence: 1 positive = {bench1:.1f}% (<40%), 2 positives = {bench2:.1f}% (>95%), grid sum = {float(np.sum(grid_post)):.6f}.")
