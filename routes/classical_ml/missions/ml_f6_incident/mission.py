META = dict(
    act=6, n=6, kind="incident", run_any=True, year=2024, title="The stacked model that trusted its own memory", tag="Debug a production ML system",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A bike-share operator forecasts hourly rentals with a stack of two models, ridge regression and 1-nearest-neighbor, plus an encoded calendar column and a drift monitor. The offline report was flawless. In production:

- The stack is **worse than expected at every training size**, and it ignores the ridge model completely.
- The encoded calendar slot (month × weekday × hour) correlates with demand at **0.97** on training rows and about **0.6** on new ones.
- The drift monitor stayed **silent** when spring and autumn weather gave way to winter and summer extremes.

Nothing crashes. Run the experiment to compare **this code** with a healthy pipeline on the same real data, commit your diagnosis, then fix all **three silent bugs**.
""",
    refs=[],
    reads=[
        dict(t="Wolpert (1992), Stacked Generalization", u="https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231"),
        dict(t="Micci-Barreca (2001), A Preprocessing Scheme for High-Cardinality Categorical Attributes", u="https://dl.acm.org/doi/10.1145/507533.507538"),
        dict(t="Breck et al. (2017), The ML Test Score: A Rubric for ML Production Readiness", u="https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/"),
    ],
    hints=[
        "In `fit_stacked_ensemble`, ask what 1-nearest-neighbor predicts for a row that is in its own training set. The meta-learner should only see predictions for rows the base models did not train on.",
        "In `target_encode_category`, a category seen once is encoded as its own target value. Encode each training row from the *other* folds, and pull small categories toward the global mean using `smoothing`.",
        "In `check_feature_drift`, a fixed gap of 1.0 between means depends on the column's units and says nothing about shape. Compare binned proportions with PSI and use `psi_threshold`.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does the stack put all of its weight on 1-nearest-neighbor?",
            options=[
                "fit_stacked_ensemble trains the meta-learner on in-sample base predictions, so it trusts the model that memorized its own training rows",
                "1-nearest-neighbor really is the better model on this data, so the meta-learner is right to use it alone",
                "The ridge penalty is too strong, so the ridge predictions are constant and carry no information",
                "The two base models are too strongly correlated, so the meta-learner has to pick one at random",
            ],
        )
    ],
    debrief="""
Three bugs, no error messages:

**1. In-sample stacking (`fit_stacked_ensemble`).** On its own training rows, 1-nearest-neighbor finds itself and is always exactly right. A meta-learner trained on those predictions gives it a weight of **1.00** and ridge **0.00**. With out-of-fold predictions the weights become **0.42** and **0.58**, and test RMSE at 400 training hours drops from **3.54** to **3.13**. The gap is there at every training size.

**2. Leaky target encoding (`target_encode_category`).** The calendar slot has 2,016 possible values and only 1,500 training rows, so most slots appear once or twice and are encoded as (nearly) their own answer: correlation **0.97** in training, **0.61** on new rows. Out-of-fold, smoothed encoding gives **0.47** and **0.58**. Look closely: the healthy encoding is not better on new rows here. What it fixes is the *promise*. Any model trained on the leaky column would rely on it as if it were almost perfect.

**3. A drift check that compares means (`check_feature_drift`).** Weather columns are scaled from 0 to 1, so a difference in means can never exceed the hardcoded 1.0, and the alarm cannot fire. Even a sensible threshold on the mean would miss this case: average temperature moves by only **0.024**, while the distribution goes from one central hump to two extremes. PSI flags **2 of 4** columns.

**The habit to keep:** whenever a number looks great, ask whether the rows behind it were used to produce it. The first two bugs are the same mistake in different places.
""",
)
