import numpy as np
from cml_lab.utils import pairwise_sq_dists


def kmeans_pp_init(X, K, seed=0):
    """Arthur-Vassilvitskii k-Means++ (D^2-weighted) centroid initialization.
    X: (n, d) array of data points.
    K: number of centroids to select (1 <= K <= n).
    Returns centroids array of shape (K, d).
    """
    # TODO 1: pick first centroid uniformly, then sample each next centroid proportional to min squared dist D^2
    raise NotImplementedError


def kmeans_fit(X, K, init="kmeans++", max_iter=100, tol=1e-6, seed=0):
    """Lloyd's k-Means clustering algorithm with empty-cluster handling.
    init: "kmeans++" or "random".
    Returns (centroids, labels, inertia) where:
      centroids: (K, d) float64 array
      labels:    (n,) int64 cluster assignments in 0..K-1
      inertia:   float sum of squared distances from each point to its assigned centroid
    """
    # TODO 2: initialize centroids, iterate assign + update (re-seeding empty clusters), stop when max shift <= tol
    raise NotImplementedError


def silhouette_score(X, labels):
    """Mean Silhouette coefficient across all samples: mean((b_i - a_i) / max(a_i, b_i)).
    Uses exact pairwise Euclidean distances. Singleton clusters contribute 0.0;
    returns 0.0 if fewer than 2 unique clusters exist.
    """
    # TODO 3: compute pairwise Euclidean distances, intra-cluster mean a_i, nearest-other-cluster mean b_i
    raise NotImplementedError
