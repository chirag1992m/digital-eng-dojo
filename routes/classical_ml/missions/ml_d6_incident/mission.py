META = dict(
    act=4, n=6, kind="incident", run_any=True, year=2022, title="100% in training, 62% on new patients", tag="Debug a kernel & distance pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A team shipped one small library of distance-based models and used it on three problems:

- The **tumour classifier** (RBF kernel, 30 measurements) scores **100%** on its training patients and **62%** on new ones. Always answering "benign" also scores 62%.
- The **wine sorter** (5 nearest neighbors, red or white) makes about **ten times** more mistakes than a colleague's version on the same wines.
- The **demand forecaster** (Gaussian process on 5pm bike rentals) swings to impossible values between observed days, while reporting almost no uncertainty.

Nothing crashes. Run the experiment to compare **this code** with a healthy pipeline on the same real data, commit your diagnosis, then fix all **three silent bugs**.
""",
    refs=[],
    reads=[
        dict(t="Hsu, Chang & Lin, A Practical Guide to Support Vector Classification (scaling and gamma)", u="https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf"),
        dict(t="Rasmussen & Williams (2006), Gaussian Processes for Machine Learning, Ch. 2.2: noisy observations", u="https://gaussianprocess.org/gpml/"),
        dict(t="Hastie, Tibshirani & Friedman, ESL Ch. 13.3: k-Nearest-Neighbor Classifiers", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "In `fit_rbf_classifier`, work out `exp(-gamma * d²)` for two tumours whose `area` differs by 200 while `gamma` is 1/30. Then decide what has to happen to the columns first, and remember to do the same to the rows passed to `predict`.",
        "In `knn_predict_mixed`, sulfur dioxide runs into the hundreds while density varies in the third decimal. Ask which columns can influence the distance. Fit the scaling on training rows only.",
        "In `gp_predict_noisy`, the argument `noise_var` is accepted but never used. Without it on the diagonal, the model believes every reading is exact.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does the tumour classifier score 100% on training patients and no better than \"always benign\" on new ones?",
            options=[
                "fit_rbf_classifier skips standardization, so large-unit columns push every kernel value between different tumours to about zero",
                "An RBF kernel needs far more than 300 training rows to work with 30 features",
                "The training set contains duplicate patients, so the training score is inflated",
                "The ridge penalty lam is too large, so the model underfits new patients",
            ],
        )
    ],
    debrief="""
Three bugs, no error messages:

**1. A kernel that only recognizes itself (`fit_rbf_classifier`).** Two *area* columns out of 30 supply **99%** of the squared distance between tumours, because area is measured in the hundreds while smoothness is around 0.1. The typical squared distance is over 200,000, so `exp(−d²/30)` is practically zero for any two different tumours. Each training tumour matches only itself, which is enough to memorize its label (**100%**). A new tumour matches nothing, so the model returns its default answer, benign (**61.7%**). Standardizing both training and new rows gives **96.7%**.

**2. Neighbors chosen by one unit (`knn_predict_mixed`).** Raw distances between wines are mostly differences in sulfur dioxide. That column does separate red from white fairly well, so the bug looks like a mediocre model and not a broken one: **7.5%** error, against **0.75%** once all 11 measurements count. This is the dangerous kind. Nobody investigates 92.5% accuracy.

**3. A forecaster that trusts every reading (`gp_predict_noisy`).** Leaving out `noise_var * I` forces the curve through every noisy observation, and between them it overshoots wildly: test RMSE is above **100** (in √rentals, where real values stay below about 32), against **3.5** when fixed. The reported σ is nearly zero throughout, so the model is certain and wrong.

**The habit to keep:** before using any distance, print how much each column contributes to it. And when training accuracy is perfect, compare the test score with the majority class first.
""",
)
