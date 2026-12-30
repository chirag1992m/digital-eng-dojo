META = dict(
    act=1, n=6, kind="incident", run_any=True, year=2022, title="The linear model that shipped garbage", tag="Debug a linear modeling pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A wine lab replaced its spreadsheet with a small linear modeling library. Unit tests on toy data passed. Then:

- The ridge model for **total sulfur dioxide** reads low on almost every wine, by about **14 mg/L**. Raising `λ` makes it worse.
- The gradient-descent model for **quality score** predicts values like 12 and 16 on a scale that tops out at 10. Its training loss looks perfect.
- A digit classifier's probabilities turn into blanks as soon as the model becomes confident.

Nothing crashes. Run the experiment to compare **this code** with a healthy pipeline on the same real data, commit your diagnosis, then fix all **three silent bugs**.
""",
    refs=[],
    reads=[
        dict(t="Hastie, Tibshirani & Friedman, ESL Ch. 3.4.1: Ridge Regression (why the intercept is not penalized)", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="Sculley et al. (2015), Hidden Technical Debt in Machine Learning Systems", u="https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html"),
        dict(t="Blanchard, Higham & Higham (2019), Accurately Computing the Log-Sum-Exp and Softmax Functions", u="https://arxiv.org/abs/1909.03469"),
    ],
    hints=[
        "In `fit_ridge_shifted`, the first column of the design matrix is all ones: its coefficient is the intercept. Look at which diagonal entries of the penalty are nonzero.",
        "In `train_scaled_gd`, the weights are learned on standardized features. Check what units `X_test` is in when those weights are applied.",
        "In `softmax_probs`, `np.exp(710)` overflows. Subtracting the row maximum from the logits changes nothing mathematically and keeps every exponent at or below zero.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does the ridge model read low by an amount that grows with `λ`?",
            options=[
                "fit_ridge_shifted penalizes the intercept along with the weights, dragging predictions toward zero",
                "The ridge penalty shrinks the feature weights, which always biases the average prediction downward",
                "The training features are collinear, so the normal equations are too ill-conditioned to solve",
                "The training wines happen to contain less sulfur dioxide than the test wines",
            ],
        )
    ],
    debrief="""
Three bugs, no error messages:

**1. Penalized intercept (`fit_ridge_shifted`).** Applying `λI` to the augmented matrix `[1, X]` also shrinks the intercept. White wines average about 138 mg/L of sulfur dioxide, so pulling the intercept toward zero lowers every prediction: **−14 mg/L** at `λ = 10` and **−47** at `λ = 50`. The healthy fit stays within 1.5 of zero at every `λ`; that small remainder is ordinary sampling error from training on 100 wines. Shrinking the *weights* does not shift the average, because the features are centered.

**2. Unscaled test rows (`train_scaled_gd`).** The mean and standard deviation from training are part of the model. Skipping them at prediction time applies weights to numbers in the wrong units: RMSE **7.5** on a quality scale where the healthy model gets **0.78**. The training loss cannot reveal this, since training rows were scaled correctly.

**3. Softmax overflow (`softmax_probs`).** `exp(z)` exceeds the float64 limit once a logit passes about 709, and infinity divided by infinity is not a number. The more confident the classifier, the more rows break: at a logit scale of 300, no digit has valid probabilities. Subtracting each row's maximum first fixes it exactly, with no approximation.

**The habit to keep:** plot predictions against actuals on held-out data. All three bugs are obvious in that picture and invisible in the training loss.
""",
)
