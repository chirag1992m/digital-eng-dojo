META = dict(
    act=5, n=2, year=1996, title="Shapes beyond spheres: DBSCAN & Spectral", tag="DBSCAN, Ward hierarchical & graph Laplacian",
    minutes=20, concepts=["density_hier"], models="",
    brief="""
k-Means carves space into convex Voronoi cells around centroids — so on interlocking crescents or concentric rings it slices straight through the true clusters, and it has no concept of outliers. To follow arbitrary curved manifolds, you need **local connectivity** instead of global Euclidean centroids.

Implement three non-centroidal clustering algorithms in pure NumPy:

1. `dbscan_fit(X, eps, min_pts=5)` — Ester et al.'s density-based clustering: identify core points (`|N_eps(p)| >= min_pts`), expand density-reachable chains into clusters `0, 1, ...`, attach border points, and label isolated outliers as **`-1`**.
2. `agglomerative_ward(X, n_clusters)` — bottom-up hierarchical clustering that starts with $n$ singletons and repeatedly merges the pair $(A, B)$ minimizing the exact Ward variance increase $\\Delta(A, B) = \\frac{n_A n_B}{n_A + n_B} \\|\\mu_A - \\mu_B\\|^2$.
3. `spectral_cluster(X, n_clusters, gamma=10.0, seed=0)` — build the RBF similarity graph $W_{ij} = \\exp(-\\gamma \\|x_i - x_j\\|^2)$ (zero diagonal), compute the symmetric normalized Laplacian $L_{\\text{sym}} = I - D^{-1/2} W D^{-1/2}$, take its bottom `n_clusters` eigenvectors, row-normalize them, and partition with k-Means++.
""",
    refs=[],
    reads=[
        dict(t="Ester, Kriegel, Sander & Xu (1996) — A Density-Based Algorithm for Discovering Clusters (DBSCAN)", u="https://cdn.aaai.org/KDD/1996/KDD96-037.pdf"),
        dict(t="Ulrike von Luxburg (2007) — A Tutorial on Spectral Clustering", u="https://arxiv.org/abs/0711.0189"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 14.3 & 14.5", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`dbscan_fit`: precompute `D_sq = pairwise_sq_dists(X)` and each point's `eps`-neighborhood `np.flatnonzero(D_sq[i] <= eps ** 2)`. Expand from unvisited core points with a queue; remember that a previously visited non-core point labeled `-1` can still be claimed as a border point!",
        "`agglomerative_ward`: track active cluster sizes `sizes`, centroids `means`, and a symmetric `(n, n)` Ward merge-cost matrix `W` initialized to `0.5 * pairwise_sq_dists(X)` with `np.inf` on the diagonal. After merging `b` into `a`, update `means[a]`, `sizes[a]`, deactivate `b`, and recompute only row/column `a` of `W`.",
        "`spectral_cluster`: use `np.linalg.eigh(L_sym)` (which returns eigenvalues in ascending order!), take `U = evecs[:, :n_clusters]`, divide each row of `U` by its L2 norm (Ng-Jordan-Weiss normalization), and cluster the rows of `T` with multi-start k-Means++.",
    ],
    predict=[
        dict(id="km_acc", q="On **two interleaving moons** (`n = 240`, noise = 0.05), what clustering accuracy does **k-Means (`K = 2`)** achieve?", lo=40.0, hi=100.0, step=1.0, start=90.0, tol=10.0, unit="%"),
        dict(id="spec_acc", q="On the exact same **two moons**, what clustering accuracy does **Spectral Clustering** (`gamma = 40`) achieve?", lo=40.0, hi=100.0, step=1.0, start=75.0, tol=10.0, unit="%"),
    ],
    knobs=[dict(id="dataset", label="Manifold geometry", options=["moons", "circles"], default="moons")],
    goal="On both two moons and concentric circles, k-Means stays below 82% while DBSCAN and Spectral Clustering both exceed 95% accuracy, and DBSCAN flags >= 90% of injected outliers as noise (-1).",
    debrief="""
**Why convex partitions fail on curved manifolds.** k-Means assigns every point to its nearest centroid, forcing linear Voronoi boundaries. On two moons, the perpendicular bisector slices off both crescent tips (~75% accuracy). On concentric circles, both rings share the exact same center `(0, 0)`, so every straight cut splits both rings in half (~50% accuracy — pure chance!). Ward hierarchical clustering minimizes the same spherical variance objective and faces the same geometric barrier (~85% on moons, ~50% on rings).

**How DBSCAN traces arbitrary shapes and rejects noise.** DBSCAN never computes a centroid at all: it chains together dense `eps`-neighborhoods of core points (`|N_eps| >= min_pts`), following crescents and rings around curves effortlessly (100% accuracy here). Isolated points with sparse neighborhoods stay labeled **`-1`** instead of contaminating cluster boundaries.

**How the graph Laplacian unfolds geometry.** Building a local RBF affinity graph `W_ij = exp(-gamma ||x_i - x_j||^2)` connects nearby points along each moon or ring while severing edges across the empty gap. The bottom eigenvectors of the normalized Laplacian `L_sym = I - D^{-1/2} W D^{-1/2}` are nearly piecewise-constant indicator functions on each connected component — mapping tangled curved manifolds to tightly separated rays on the unit sphere where ordinary k-Means succeeds instantly.

**On real data.** On real digits the ranking changes. Ward recovers the classes best (**85%** purity), ahead of spectral (**79%**) and k-Means (**75%**). DBSCAN does worst: at `eps = 1.4` it labels **41%** of images as noise, since no single density threshold fits 64-dimensional data. The winner depends on the shape of your data.""",
)
