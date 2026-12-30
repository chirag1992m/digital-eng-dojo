import numpy as np
from cml_lab.utils import pairwise_sq_dists


def kmeans_pp_init(X, K, seed=0):
    """Arthur-Vassilvitskii k-Means++ (D^2-weighted) centroid initialization.
    X: (n, d) array of data points.
    K: number of centroids to select (1 <= K <= n).
    Returns centroids array of shape (K, d).
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    centroids = np.empty((K, d), dtype=np.float64)
    first = int(rng.integers(0, n))
    centroids[0] = X[first]
    min_sq = np.sum((X - centroids[0]) ** 2, axis=1)
    for k in range(1, K):
        total = float(np.sum(min_sq))
        if total <= 1e-15:
            idx = int(rng.integers(0, n))
        else:
            probs = min_sq / total
            idx = int(rng.choice(n, p=probs))
        centroids[k] = X[idx]
        sq = np.sum((X - centroids[k]) ** 2, axis=1)
        min_sq = np.minimum(min_sq, sq)
    return centroids


def kmeans_fit(X, K, init="kmeans++", max_iter=100, tol=1e-6, seed=0):
    """Lloyd's k-Means clustering algorithm with empty-cluster handling.
    init: "kmeans++" or "random".
    Returns (centroids, labels, inertia) where:
      centroids: (K, d) float64 array
      labels:    (n,) int64 cluster assignments in 0..K-1
      inertia:   float sum of squared distances from each point to its assigned centroid
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    if init == "kmeans++":
        centroids = kmeans_pp_init(X, K, seed=seed)
    elif init == "random":
        idx = rng.choice(n, size=K, replace=K > n)
        centroids = X[idx].copy()
    else:
        raise ValueError(f"Unknown init method: {init}")

    row_idx = np.arange(n)
    for _ in range(max_iter):
        dists_sq = pairwise_sq_dists(X, centroids)
        labels = np.argmin(dists_sq, axis=1)
        point_err = dists_sq[row_idx, labels].copy()
        new_centroids = np.empty_like(centroids)
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                new_centroids[k] = np.mean(X[mask], axis=0)
            else:
                farthest = int(np.argmax(point_err))
                new_centroids[k] = X[farthest]
                point_err[farthest] = -1.0
        shift = float(np.sqrt(np.max(np.sum((new_centroids - centroids) ** 2, axis=1))))
        centroids = new_centroids
        if shift <= tol:
            break

    dists_sq = pairwise_sq_dists(X, centroids)
    labels = np.argmin(dists_sq, axis=1).astype(np.int64)
    inertia = float(np.sum(dists_sq[row_idx, labels]))
    return centroids, labels, inertia


def silhouette_score(X, labels):
    """Mean Silhouette coefficient across all samples: mean((b_i - a_i) / max(a_i, b_i)).
    Uses exact pairwise Euclidean distances. Singleton clusters contribute 0.0;
    returns 0.0 if fewer than 2 unique clusters exist.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= n:
        return 0.0

    D = np.sqrt(pairwise_sq_dists(X))
    scores = np.zeros(n, dtype=np.float64)
    for c in unique:
        mask_c = labels == c
        cnt_c = int(np.sum(mask_c))
        if cnt_c <= 1:
            continue
        a = np.sum(D[mask_c][:, mask_c], axis=1) / (cnt_c - 1)
        b = np.full(cnt_c, np.inf, dtype=np.float64)
        for other in unique:
            if other == c:
                continue
            mask_o = labels == other
            mean_other = np.mean(D[mask_c][:, mask_o], axis=1)
            b = np.minimum(b, mean_other)
        denom = np.maximum(a, b)
        scores[mask_c] = np.where(denom > 0.0, (b - a) / denom, 0.0)
    return float(np.mean(scores))
