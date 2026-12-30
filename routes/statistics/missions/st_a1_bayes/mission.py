META = dict(
    act=1, n=1, year=1763, title="Update on the evidence", tag="Bayes, base rates & log-odds",
    minutes=15, concepts=["bayes"], models="",
    brief="""
A diagnostic test has **99% sensitivity** and a **1% false-positive rate**. A patient tests positive. Intuition says they almost certainly have the condition. Bayes' theorem says: **check the base rate first**.

Implement three building blocks of Bayesian updating:

1. `posterior(prior, sensitivity, false_positive_rate)` — single-test positive predictive value $P(H \\mid +)$.
2. `log_odds_update(prior, likelihood_ratios)` — sequential updating across many independent pieces of evidence in **log-odds space**, so multiplying hundreds of likelihood ratios never underflows to `0 / 0 = NaN`.
3. `bayes_grid(priors, likelihoods)` — normalized posterior over a discrete grid of competing hypotheses, computed via `logsumexp` from `stat_lab.math_utils`.
""",
    refs=[],
    reads=[
        dict(t="Blitzstein & Hwang — Introduction to Probability (Stat 110)", u="https://projects.iq.harvard.edu/stat110/home"),
        dict(t="Seeing Theory — Conditional Probability", u="https://seeing-theory.brown.edu/compound-probability/index.html"),
        dict(t="Allen Downey — Think Bayes 2e", u="https://allendowney.github.io/ThinkBayes2/"),
    ],
    hints=[
        "`posterior`: true positives are `prior * sensitivity`, false positives are `(1 - prior) * false_positive_rate`. Divide `tp / (tp + fp)`.",
        "`log_odds_update`: start with `log_odds = math.log(prior / (1 - prior))`, add `np.sum(np.log(likelihood_ratios))`, then map back to probability with `sigmoid(log_odds)` from `stat_lab.math_utils`.",
        "`bayes_grid`: compute `log_joint = np.log(priors) + np.log(likelihoods)` (setting zero entries to `-np.inf`), subtract `logsumexp(log_joint)`, and exponentiate.",
    ],
    predict=[
        dict(id="ppv1", q="A test has **99% sensitivity** and **1% false-positive rate**. At **0.5% prevalence**, a patient tests positive once. What is the probability they actually have the disease?", lo=0.0, hi=100.0, step=1.0, start=80.0, tol=15.0, unit="%"),
        dict(id="ppv2", q="The same patient takes a **second independent** 99%-accurate test and tests positive again. What is the posterior probability now?", lo=0.0, hi=100.0, step=1.0, start=60.0, tol=10.0, unit="%"),
    ],
    knobs=[dict(id="prevalence", label="Disease prevalence", options=[0.001, 0.005, 0.05], default=0.005)],
    goal="At 0.5% prevalence, one positive test stays below 40% PPV while two independent positives exceed 95%, and multi-hypothesis grid posteriors remain normalized.",
    debrief="""
At **0.5% prevalence**, out of 10,000 people only **50** actually have the disease, while **9,950** do not. A 99%-accurate test catches almost all 50 true cases (~49.5), yet its 1% false-positive rate still flags **99.5 healthy people**. Two out of three positive screens are false alarms — PPV is only **33.2%**.

Working in **odds** makes sequential evidence effortless. The prior odds are `0.005 / 0.995 ≈ 1 : 199`. One positive test has likelihood ratio `LR+ = 0.99 / 0.01 = 99`, lifting the odds to `~1 : 2` (33.2%). A **second independent** positive multiplies the odds by 99 again to `~49 : 1`, rocketing the posterior to **98.0%**.

Adding log-likelihood ratios in log-odds space (`log_odds += sum(log(LR))`) and normalizing multi-hypothesis grids via `logsumexp` prevents the `0 / 0 = NaN` underflow that kills naive product-of-probabilities implementations once you accumulate dozens or hundreds of observations.

**On real data.** In 5,574 real text messages, 13% are spam. Seeing the word "claim" lifts that to **99%**, and "later" drops it below **1%**. Bayes' rule, fitted on the first 3,000 messages, tracks what happens in the later ones, though "free" was less incriminating there (69% against a predicted 79%). Adding up the log-likelihood ratios of 24 words catches **75%** of spam while flagging **0.8%** of genuine texts, even though words are not really independent.
""",
)
