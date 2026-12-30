META = dict(
    act=6, n=2, year=2008,
    title="Isolate the strange: Isolation Forest & LOF",
    tag="Path-length isolation, Mahalanobis & LOF",
    minutes=20, concepts=["isolation"], models="",
    brief="""
Real telemetry rarely sits in one neat Gaussian blob—normal traffic often forms multiple clusters of wildly different densities. Global ellipsoid rules miss local anomalies completely, while naive nearest-neighbor distances mistake sparse normal clusters for outliers.

Implement three classic anomaly detectors from scratch in NumPy:

1. `mahalanobis_distance(X, mean, cov, reg=1e-6)` — covariance-whitened distance $\\sqrt{(x - \\mu)^\\top (\\Sigma + \\text{reg}\\,I)^{-1} (x - \\mu)}$ using a regularized linear solve.
2. `local_outlier_factor(X, k=10)` — exact Breunig et al. (2000) Local Outlier Factor: $k$-distance, reachability distance $\\max(k\\text{-dist}(o), d(p, o))$, local reachability density $\\text{lrd}(p)$, and $\\text{LOF}(p) = \\frac{1}{k}\\sum_{o \\in N_k(p)} \\text{lrd}(o) / \\text{lrd}(p)$.
3. `c_factor(n)` and `IsolationForest(n_trees=80, max_samples=128, seed=0)` — ensemble of random axis-aligned split trees with harmonic path-length normalization $c(n) = 2(\\ln(n - 1) + 0.5772156649) - 2(n - 1)/n$ and anomaly score $s(x, n) = 2^{-\\mathbb{E}[h(x)] / c(n)}$.
""",
    refs=[],
    reads=[
        dict(t="Liu, Ting & Zhou (2008) — Isolation Forest (ICDM)", u="https://doi.org/10.1109/ICDM.2008.17"),
        dict(t="Breunig et al. (2000) — LOF: Identifying Density-Based Local Outliers (SIGMOD)", u="https://doi.org/10.1145/342009.335388"),
        dict(t="scikit-learn User Guide — Novelty and Outlier Detection", u="https://scikit-learn.org/stable/modules/outlier_detection.html"),
    ],
    hints=[
        "`mahalanobis_distance`: form `cov_reg = cov + reg * np.eye(d)`, solve `sol = np.linalg.solve(cov_reg, (X - mean).T)`, then return `np.sqrt(np.maximum(0.0, np.sum((X - mean).T * sol, axis=0)))`.",
        "`local_outlier_factor`: compute pairwise Euclidean distances via `np.sqrt(pairwise_sq_dists(X))`, set the diagonal to `np.inf`, select the `k` nearest neighbors per row with `np.argpartition`, compute `k_dist = np.max(nbr_dists, axis=1)`, `reach = np.maximum(k_dist[nbrs], nbr_dists)`, `lrd = 1.0 / np.maximum(np.mean(reach, axis=1), 1e-12)`, and `lof = np.mean(lrd[nbrs], axis=1) / lrd`.",
        "`IsolationForest`: grow each tree on a random subsample of size `psi = min(max_samples, n)` up to `max_depth = ceil(log2(max(psi, 2)))`, picking a random non-constant feature and uniform threshold in `[min, max]`. At a leaf of size `sz`, add `c_factor(sz)` to the traversal depth, average path lengths across trees, and return `2.0 ** (-avg_h / c_factor(psi))`.",
    ],
    predict=[
        dict(
            id="mahal_local_auc",
            q="On the bimodal dataset (one tight cluster + one wide cluster), what **ROC-AUC** does single-Gaussian **Mahalanobis distance** achieve on the **local fringe anomalies** sitting just outside the tight cluster? (`0.50` = random guess, `1.00` = perfect)",
            lo=0.30, hi=1.00, step=0.05, start=0.85, tol=0.15, unit="",
        ),
        dict(
            id="lof_local_auc",
            q="On those exact same **local fringe anomalies**, what **ROC-AUC** does **Local Outlier Factor (LOF, k=15)** achieve?",
            lo=0.50, hi=1.00, step=0.02, start=0.76, tol=0.08, unit="",
        ),
    ],
    knobs=[dict(id="n_trees", label="Isolation Forest trees", options=[10, 50, 120], default=50)],
    goal="Isolation Forest achieves > 0.95 ROC-AUC on global outliers, LOF achieves > 0.95 ROC-AUC on local fringe anomalies, and LOF beats Mahalanobis overall ROC-AUC by > 0.15.",
    debrief="""
Different anomalies violate different geometric assumptions—no single detector wins everywhere:

**1. Mahalanobis assumes a single convex ellipsoid.** On bimodal data (tight cluster at `x = −4`, wide cluster at `x = +4`), the global mean lands in the empty valley at `x = 0` and the covariance stretches wildly along `x`. Local fringe anomalies near the tight cluster sit *closer* to the global center than normal points in the wide cluster, collapsing Mahalanobis local-fringe ROC-AUC to near random chance (**~0.51**).

**2. Isolation Forest isolates global outliers in `O(n log n)` without pairwise distances.** Random axis-aligned cuts slice off far-away anomalies near the root (`E[h] ≈ 4.4` vs `≈ 11.2` for normal points), achieving **~1.00 ROC-AUC** on global outliers while scaling effortlessly to large datasets. Its blind spot is subtle local fringe points near a dense cluster whose isolation depth rivals the outer rim of a much sparser normal cluster (ROC-AUC ~0.89, but PR-AUC only ~0.14).

**3. LOF compares each point's local density to its neighbors' density.** Normal points in *both* the tight cluster and the wide cluster share their neighbors' density, so both receive `LOF ≈ 1.0`. A fringe anomaly sitting 1.25 units off the tight cluster has far lower density than its neighbors, spiking `LOF` and pushing local-fringe ROC-AUC to **~1.00**—at the price of `O(n²)` distance computation.

**On real data.** On a real problem, finding 20 malignant tumours among 357 benign ones without labels, the ranking changes. Isolation Forest leads (ROC-AUC **0.95**), with LOF at **0.91** and Mahalanobis at **0.90**. These anomalies are globally extreme, not locally hidden, so the global method suits them.""",
)
