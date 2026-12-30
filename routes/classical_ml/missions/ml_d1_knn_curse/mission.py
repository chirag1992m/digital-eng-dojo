META = dict(
    act=4, n=1, year=1967, title="Neighbors & the curse of dimensionality", tag="Weighted k-NN & distance concentration",
    minutes=15, concepts=["knn_curse"], models="",
    brief="""
Nearest-neighbor classification needs zero training loop — just measure distances and take a vote. In 2D it looks almost magical. In 100D, geometry betrays you: **every point becomes nearly equidistant from every other point**, so "nearest" loses all meaning.

Implement three distance & neighbor primitives in pure NumPy:

1. `pairwise_distance(A, B, metric="euclidean")` — exact pairwise distance matrix supporting `"euclidean"` (via `pairwise_sq_dists` from `cml_lab.utils`), `"manhattan"` ($L_1$), and `"cosine"` ($1 - \\cos\\theta$).
2. `knn_predict(X_train, y_train, X_test, k=5, weights="uniform", metric="euclidean")` — $k$-NN classifier supporting `"uniform"` majority voting and inverse-distance `"distance"` weighting (with safe handling when a test point matches a training point at distance `0`).
3. `distance_concentration(X)` — mean ratio $d_{\\min}(x_i) / d_{\\max}(x_i)$ of nearest-to-farthest **non-self** Euclidean neighbor across all points in `X`.
""",
    refs=[],
    reads=[
        dict(t="Hastie, Tibshirani & Friedman — The Elements of Statistical Learning (Ch. 2.5 & 13.3)", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="Beyer et al. (1999) — When Is \"Nearest Neighbor\" Meaningful?", u="https://link.springer.com/chapter/10.1007/3-540-49257-7_15"),
        dict(t="Pedro Domingos (2012) — A Few Useful Things to Know About Machine Learning", u="https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf"),
    ],
    hints=[
        "`pairwise_distance`: use `np.sqrt(pairwise_sq_dists(A, B))` for Euclidean, `np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)` for Manhattan, and `1.0 - np.clip((A @ B.T) / (na @ nb.T), -1.0, 1.0)` for cosine.",
        "`knn_predict`: sort each row of `D` to grab the `k` smallest distances and labels. For `weights='distance'`, check if any neighbor has `d <= 1e-12` (exact match gets weight `1`, others `0`); otherwise use `1.0 / np.maximum(d, 1e-12)`.",
        "`distance_concentration`: compute `D = pairwise_distance(X, X, 'euclidean')`, replace the diagonal with `+inf` to get `d_min`, replace the diagonal with `-inf` to get `d_max`, and return `mean(d_min / d_max)`.",
    ],
    predict=[
        dict(id="conc_100", q="Draw 250 points uniformly in the 100-D unit hypercube `[0, 1]^100`. What is the mean nearest-to-farthest neighbor distance ratio `d_min / d_max` (in %)?", lo=0.0, hi=100.0, step=1.0, start=20.0, tol=15.0, unit="%"),
        dict(id="acc_100", q="5-NN scores ~100% on 2D concentric circles. Append **98 pure-noise Gaussian features** (`d = 100` total) and run 5-NN again. What does test accuracy drop to?", lo=40.0, hi=100.0, step=1.0, start=85.0, tol=15.0, unit="%"),
    ],
    knobs=[dict(id="k", label="Neighbors k", options=[1, 5, 21], default=5)],
    goal="At d=100, distance concentration d_min/d_max exceeds 65% (vs <15% at d=2), and 5-NN accuracy on 2 signal + (d-2) noise features collapses by > 25 percentage points.",
    debrief="""
In 2D, the nearest of 250 uniform points is **~30x closer** than the farthest (`d_min / d_max ≈ 3%`). By `d = 100`, the squared distance between two independent uniform points concentrates tightly around `d / 6 = 16.7` with relative standard deviation shrinking as `O(1 / sqrt(d))` — pushing `d_min / d_max` to **~73%**!

When you mix **2 true signal features** with **98 unit-variance noise features**, Euclidean distance sums 98 random squared differences onto just 2 informative ones. The noise overwhelms local geometry, and 5-NN test accuracy plunges from **100%** at `d = 2` to **~54%**, right next to the **50% coin-flip floor** at `d = 100`.

Meanwhile, on clean 2D moons `k` barely matters: accuracy sits near 98.6% for `k = 1..11`, then uniform voting slips slightly at `k ≥ 15` as distant neighbors across the boundary get a vote. **Inverse-distance weighting** keeps the larger `k` at 98.6%.

**On real data.** Real data is kinder than uniform noise. Handwritten digits have 64 dimensions, yet `d_min / d_max` is only **32%** and 5-NN scores **97.5%**, because the images lie near a much lower-dimensional surface. Append 2,000 random columns and accuracy falls to **47%**: irrelevant dimensions do the damage.""",
)
