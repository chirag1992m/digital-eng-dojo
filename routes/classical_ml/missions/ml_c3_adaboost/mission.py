META = dict(
    act=3, n=3, year=1997, title="Reweight the hard mistakes: AdaBoost", tag="Decision stumps, exponential loss & margins",
    minutes=18, concepts=["adaboost"], models="",
    brief="""
A single decision stump is barely better than a coin flip on curved two-moons data. **AdaBoost** turns a sequence of weak stumps into a razor-sharp nonlinear classifier by exponentially reweighting the training points that previous stumps got wrong.

More surprisingly, AdaBoost often drives training error to **0%** early — and then *keeps improving test error* for dozens more rounds because it continues pushing up normalized **classification margins** $y_i F(x_i) / \\sum_m \\alpha_m$. Yet that same exponential loss has a famous Achilles heel: **label noise**.

Implement:

1. `weighted_stump_fit(X, y_pm1, sample_weights)` — finds `(feature, threshold, polarity, weighted_error)` minimizing weighted error in $O(d \\cdot n \\log n)$ via sorted cumulative weights.
2. `AdaBoostClassifier(n_estimators=50)` — computes $\\alpha_m = \\tfrac{1}{2}\\ln\\frac{1 - \\epsilon_m}{\\epsilon_m}$, updates $w_i \\leftarrow w_i \\exp(-\\alpha_m y_i h_m(x_i))$ and normalizes, with `fit`, `decision_function`, `predict`, and `margins`.
""",
    refs=[],
    reads=[
        dict(t="Freund & Schapire (1997) — A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting", u="https://www.sciencedirect.com/science/article/pii/S002200009791504X"),
        dict(t="Schapire, Freund, Bartlett & Lee (1998) — Boosting the Margin", u="https://projecteuclid.org/journals/annals-of-statistics/volume-26/issue-5/Boosting-the-margin-a-new-explanation-for-the-effectiveness-of/10.1214/aos/1024691352.full"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 10.1–10.4 (Boosting and Additive Trees)", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`weighted_stump_fit`: normalize weights `w = w / sum(w)`. After sorting feature `j`, compute prefix sums `cum_pos` (weight of `+1` rows on the left) and `cum_neg` (weight of `-1` rows on the left). For `polarity = +1` (left predicts `-1`, right predicts `+1`), weighted error is `cum_pos + (W_neg - cum_neg)`. For `polarity = -1`, weighted error is simply `1.0 - err_pos`!",
        "Never split between tied feature values (`xs[1:] > xs[:-1] + 1e-12`), and also test a boundary threshold `xs[0] - 1.0` (predicting all `+1` or all `-1`) so weighted error is guaranteed `<= 0.5`.",
        "In `AdaBoostClassifier.fit`, stop early if `eps >= 0.5 - 1e-12`, clip `eps` away from `0` and `1` before `0.5 * math.log((1 - eps) / eps)`, and normalize `w` after `w *= np.exp(-alpha * y * pred)`. In `margins(X, y_pm1)`, divide `y * decision_function(X)` by `sum(self.alphas_)`.",
    ],
    predict=[
        dict(id="clean_acc", q="On clean two-moons data (`label_noise = 0`), a single decision stump reaches ~85% accuracy. What **test accuracy** does 100-round AdaBoost achieve?", lo=50.0, hi=100.0, step=1.0, start=85.0, tol=8.0, unit="%"),
        dict(id="noisy_acc", q="Now randomly flip **12% of training labels** (keeping test labels clean). Because exponential loss obsesses over mislabeled outliers, what **test accuracy** does 100-round AdaBoost drop to?", lo=50.0, hi=100.0, step=1.0, start=75.0, tol=10.0, unit="%"),
    ],
    knobs=[dict(id="label_noise", label="Random label flip rate", options=[0.0, 0.08, 0.18], default=0.0)],
    goal="On clean two-moons, 100-round AdaBoost exceeds 94% test accuracy and lifts the 10th-percentile training margin after round 10, while 12% label noise shifts > 2x higher mean sample weight onto flipped training points.",
    debrief="""
AdaBoost minimizes **exponential loss** $\\sum_i \\exp(-y_i F(x_i))$ by coordinate descent in function space. Even after every single training example sits on the correct side of the boundary (0% training error), exponential loss keeps rewarding larger positive margins $y_i F(x_i) / \\sum_m \\alpha_m$ — explaining Schapire et al.'s (1998) observation that test error often keeps falling long after training error hits zero.

The flip side of $\\exp(-y_i F(x_i))$ appears immediately under **label noise**. A mislabeled point deep inside the opposite moon has a large negative margin, so its sample weight grows exponentially round after round — ending up **~6x heavier** than clean training points. Later stumps contort the decision boundary to rescue those impossible outliers, costing about 2 points of clean test accuracy here (99.7% → 97.8%) and more as the flip rate climbs. Switching to gentler losses (log-loss or Huber in Gradient Boosting) fixes this fragility.

**On real data.** On real breast cancer data, one stump already gets **91.5%**, because a single nucleus measurement is very informative. Sixty stumps reach **~96.6%** on test and 100% on train, with no collapse from overfitting.""",
)
