META = dict(
    act=5, n=6, kind="incident", run_any=True, year=2023, title="The PCA pipeline that rediscovered the average", tag="Debug an unsupervised pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A team built an unsupervised toolkit for exploring new datasets. There are no labels to check against, so nobody noticed anything for months. Then someone compared it with a reference:

- Compressing digit images to **one component** misses **97%** of the variance. The reference misses 85%.
- On wine chemistry, the first component claims **96%** of all variance, and the PCA map mixes red and white wines more than it should.
- Clustering a digit archive finds groups that match the true digits for **73%** of images. The reference reaches 79% with the same algorithm.

Nothing crashes, and every plot looks plausible. Run the experiment to compare **this code** with a healthy pipeline on the same real data, commit your diagnosis, then fix all **three silent bugs**.
""",
    refs=[],
    reads=[
        dict(t="Shlens (2014), A Tutorial on Principal Component Analysis", u="https://arxiv.org/abs/1404.1100"),
        dict(t="Arthur & Vassilvitskii (2007), k-means++: The Advantages of Careful Seeding", u="https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf"),
        dict(t="scikit-learn: Importance of Feature Scaling (PCA on wine data)", u="https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html"),
    ],
    hints=[
        "In `fit_pca_uncentered`, the SVD measures spread around the **origin**. Variance is spread around the mean. Remember to add the mean back when rebuilding.",
        "In `scale_and_pca`, sulfur dioxide runs to hundreds of mg/L while density varies in the third decimal. Ask which column wins a contest for largest variance.",
        "In `cluster_with_kmeans`, the starting centers are the first `K` rows. If the file is sorted, those all come from one group. Spread the starts out (k-means++) and keep the best of several attempts.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does one PCA component rebuild digit images barely better than showing the average image every time?",
            options=[
                "fit_pca_uncentered runs the SVD without subtracting the mean, so the first component points at the average row instead of along the variation",
                "One component can never capture more than a few percent of the variance of 64 pixels",
                "The digit pixels are not standardized, so a single bright pixel dominates the first component",
                "The SVD returned the components in ascending order, so the weakest one was kept",
            ],
        )
    ],
    debrief="""
Three bugs, no error messages:

**1. PCA without centering (`fit_pca_uncentered`).** Digit images share a lot of ink in the middle, so seen from the origin, the strongest direction is simply the average image. The first component here lines up with it almost perfectly (|cos| = **1.00**; the healthy one has 0.01). It spends the most valuable component on something a single stored vector provides for free: one component misses **97%** of the variance, against **85%** when centered. With more components the gap shrinks (33% against 32% at 8), which is why the bug is easy to miss.

**2. PCA on mixed units (`scale_and_pca`).** In raw units, total sulfur dioxide has by far the largest numbers, so it takes over component 1 (**96%** of the variance). Change its unit from mg/L to g/L and the whole analysis changes. After standardizing, component 1 holds **28%**, and on the 2D map a wine's nearest neighbour has the same colour **97%** of the time, up from **90%**.

**3. k-means started from the first K rows (`cluster_with_kmeans`).** In a sorted file, all 10 starting centers are images of the digit 0. On digits, which overlap, Lloyd's iterations mostly recover: purity **73%**, against **79%** with k-means++ and 8 restarts. Shuffling the file is not a fix, because a single start is a lottery ticket: six shuffles gave anywhere from 64% to 78%. When the groups are far apart and the file is sorted, as in the tests, the centers cannot cross the gaps and whole clusters get merged.

**The habit to keep:** with no labels there is no accuracy to warn you. Try changes that should *not* matter: add a constant, change a unit, shuffle the rows. If the answer moves, you have a bug.
""",
)
