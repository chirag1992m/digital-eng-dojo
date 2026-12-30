META = dict(
    act=5, n=1, year=2007, title="Partition & initialize: k-Means++ & Silhouette", tag="Lloyd's algorithm, D² seeding & Silhouette",
    minutes=18, concepts=["kmeans"], models="",
    brief="""
Lloyd's k-Means algorithm alternates two dead-simple steps — assign each point to its nearest centroid, then move each centroid to its cluster's mean — yet **initialization decides everything**. Uniform random seeding routinely splits one true cluster in half while merging two distant clusters into a bad local minimum that Lloyd's loop can never escape.

Implement three core unsupervised clustering primitives in pure NumPy:

1. `kmeans_pp_init(X, K, seed=0)` — Arthur & Vassilvitskii's **$D^2$-weighted seeding**: pick the first centroid uniformly at random, then pick each subsequent centroid with probability proportional to its squared distance $D(x)^2$ to the nearest already-chosen centroid.
2. `kmeans_fit(X, K, init="kmeans++", max_iter=100, tol=1e-6, seed=0)` — Lloyd's assign-and-update loop supporting both `"kmeans++"` and `"random"` initialization, safe empty-cluster recovery, returning `(centroids, labels, inertia)`.
3. `silhouette_score(X, labels)` — Rousseeuw's exact mean silhouette coefficient $\\frac{1}{n}\\sum_i \\frac{b_i - a_i}{\\max(a_i, b_i)}$ using pairwise Euclidean distances to choose $K$ without ground-truth labels.
""",
    refs=[],
    reads=[
        dict(t="Arthur & Vassilvitskii (2007) — k-means++: The Advantages of Careful Seeding", u="https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf"),
        dict(t="Google ML Crash Course — Clustering", u="https://developers.google.com/machine-learning/clustering"),
        dict(t="Rousseeuw (1987) — Silhouettes: A graphical aid to cluster validation", u="https://www.sciencedirect.com/science/article/pii/0377042787901257"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 14.3 (Cluster Analysis)", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`kmeans_pp_init`: maintain `min_sq`, the minimum squared Euclidean distance from each row of `X` to the centroids chosen so far. At each step draw the next index with probabilities `min_sq / np.sum(min_sq)` (falling back to uniform if `total <= 0`).",
        "`kmeans_fit`: use `pairwise_sq_dists(X, centroids)` from `cml_lab.utils`, assign `labels = np.argmin(dists_sq, axis=1)`, and update each centroid to `X[mask].mean(axis=0)`. If a cluster is empty, re-seed it at the point with the largest squared distance to its current centroid.",
        "`silhouette_score`: compute the full Euclidean distance matrix `D = np.sqrt(pairwise_sq_dists(X))`. For each cluster `c` of size `m > 1`, `a` is the sum of intra-cluster distances divided by `m - 1`, and `b` is the minimum mean distance to any other cluster `other != c`. Singletons get score `0.0`.",
    ],
    predict=[
        dict(id="rand_trap", q="On **6 unevenly spaced clusters** (`K_true = 6`), across **25 random restarts**, what percentage of **uniform random** initializations get trapped in a suboptimal local minimum (inertia > 1.5x optimal)?", lo=0.0, hi=100.0, step=5.0, start=25.0, tol=20.0, unit="%"),
        dict(id="sil_peak", q="On the same **6 well-separated clusters** (nearest cluster distance ~10, σ = 0.5), what is the **Silhouette score** at the true `K = 6`?", lo=0.0, hi=1.0, step=0.05, start=0.50, tol=0.12, unit=""),
    ],
    knobs=[dict(id="K_true", label="True number of clusters", options=[4, 6, 8], default=6)],
    goal="At K_true = 6, k-Means++ cuts local-minimum trap rate and mean inertia by > 40% versus uniform random seeding, and Silhouette peaks sharply at the true K = 6 (> 0.80).",
    debrief="""
**Why uniform random seeding traps Lloyd's algorithm.** When you pick `K = 6` random points from 6 equal-sized clusters, the birthday problem guarantees you will hit all 6 clusters only `6! / 6^6 = 1.5%` of the time. Whenever one cluster receives two seeds while a non-adjacent cluster receives none, Lloyd's local Voronoi updates stay permanently locked: the double-seeded cluster splits in half while two neighboring clusters merge into a single blob, multiplying inertia by **10x–20x**.

**Why $D^2$ weighting fixes it.** After choosing the first seed, every point in an unseeded cluster sits ~10 units away (`D² ≈ 100`) while points in the seeded cluster sit ~1 unit away (`D² ≈ 1`). Sampling proportionally to $D^2$ therefore places the next centroid in an unseeded cluster with >95% probability, achieving an $O(\\log K)$ approximation guarantee in expectation before a single Lloyd step even runs.

**Reading Elbow, Silhouette, and spherical limits.** Inertia always drops monotonically as $K$ increases, forming a bend ("elbow") at `K_true`, while **Silhouette** peaks sharply at `K_true` (`~0.91`) because both under-clustering (merging neighbors increases $a_i$) and over-clustering (splitting a Gaussian slashes $b_i$) hurt `(b_i - a_i) / max(a_i, b_i)`. Even with perfect initialization, however, k-Means assumes equal-radius Euclidean spheres — on `make_anisotropic_clusters` (slanted ellipses), its Voronoi cuts slice off cluster tips and accuracy drops to **~80%**.

**On real data.** On 500 real handwritten digits with labels hidden, the Silhouette score peaks at exactly **K = 10**, but at only **0.19**, because real clusters touch. The clusters match the true digits for **74%** of images.""",
)
