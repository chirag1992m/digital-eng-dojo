META = dict(
    act=3, n=6, kind="incident", run_any=True, year=2021, title="The random forest that trusted a random number", tag="Debug a tree & boosting pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A bike-share team models hourly rentals with trees. Someone left a **randomly generated row ID** in the feature table, which turned out to be a useful accident:

- The feature importance report says the random ID is the **second most important** driver of bike rentals, ahead of the season.
- The boosted model's error **grows** every round, from 6.8 to nearly 60.
- The "random forest" with 20 trees is no better than one tree.

Nothing crashes. Run the experiment to compare **this code** with a healthy pipeline on real Washington DC data, commit your diagnosis, then fix all **three silent bugs**.
""",
    refs=[],
    reads=[
        dict(t="Parr, Turgutlu, Csiszar & Howard: Beware Default Random Forest Importances", u="https://explained.ai/rf-importance/"),
        dict(t="Strobl et al. (2007), Bias in random forest variable importance measures", u="https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25"),
        dict(t="Breiman (2001), Random Forests", u="https://link.springer.com/article/10.1023/A:1010933404324"),
    ],
    hints=[
        "`rank_feature_importances` receives `X_val` and `y_val` but never uses them. Measure how much validation error rises when you shuffle one column at a time.",
        "In `fit_gbdt_regressor`, each tree is added to the running prediction. Ask what the next tree should be aiming at once some of the target is already explained.",
        "In `fit_random_forest`, look for the two sources of randomness: which *rows* each tree sees and which *features* each split may use. Both are missing.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does a random number rank as the second most important feature?",
            options=[
                "rank_feature_importances reports in-sample impurity reduction, which rewards high-cardinality noise that trees can split endlessly",
                "The random ID is correlated with the hour of day by chance, so it carries real signal",
                "Random forests cannot handle continuous features and yes/no features in the same table",
                "The forest has too few trees for the importance scores to settle down",
            ],
        )
    ],
    debrief="""
Three bugs, no error messages:

**1. In-sample impurity importance (`rank_feature_importances`).** Impurity reduction is measured on the rows the tree was grown on. A yes/no feature offers one split point; a random number offers hundreds, and deep in the tree some of them always reduce training error by luck. Those lucky gains add up to **22%** of the total here, more than the season (16%). Permutation importance asks a better question, *how much worse are held-out predictions without this column?*, and gives the ID about **0.1%**.

**2. Boosting on the raw target (`fit_gbdt_regressor`).** Each tree must fit the *residual* `y − pred`. Fitting `y` every time adds another 15% of the full target each round, so the prediction overshoots without limit: RMSE **59** after 30 rounds, against **3.3** when fixed.

**3. A forest of clones (`fit_random_forest`).** With no bootstrap and every feature available at every split, the 20 trees are nearly identical (spread 0.06, against 3.3 when fixed), and averaging copies changes nothing. The fixed forest starts out *worse* with one tree (5.0 against 3.7) and ends up better with twenty (**3.48** against **3.68**). Individual trees get weaker, but their mistakes stop lining up.

**The habit to keep:** add a random column to your own feature tables on purpose. Anything your importance report ranks below it is noise, and if it ranks high, distrust the report.
""",
)
