from collections import deque
import numpy as np
from cml_lab.utils import pairwise_sq_dists


def _kmeans_pp_cluster(X, K, n_init=6, max_iter=80, seed=0):
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    best_inertia = np.inf
    best_labels = np.zeros(n, dtype=np.int64)
    row_idx = np.arange(n)

    for r in range(n_init):
        rng = np.random.default_rng(seed + r)
        centroids = np.empty((K, d), dtype=np.float64)
        centroids[0] = X[int(rng.integers(0, n))]
        min_sq = np.sum((X - centroids[0]) ** 2, axis=1)
        for k in range(1, K):
            total = float(np.sum(min_sq))
            if total <= 1e-15:
                idx = int(rng.integers(0, n))
            else:
                idx = int(rng.choice(n, p=min_sq / total))
            centroids[k] = X[idx]
            min_sq = np.minimum(min_sq, np.sum((X - centroids[k]) ** 2, axis=1))

        for _ in range(max_iter):
            dists_sq = pairwise_sq_dists(X, centroids)
            labels = np.argmin(dists_sq, axis=1)
            new_c = np.empty_like(centroids)
            err = dists_sq[row_idx, labels].copy()
            for k in range(K):
                mask = labels == k
                if np.any(mask):
                    new_c[k] = np.mean(X[mask], axis=0)
                else:
                    far = int(np.argmax(err))
                    new_c[k] = X[far]
                    err[far] = -1.0
            if float(np.max(np.sum((new_c - centroids) ** 2, axis=1))) <= 1e-12:
                centroids = new_c
                break
            centroids = new_c

        dists_sq = pairwise_sq_dists(X, centroids)
        labels = np.argmin(dists_sq, axis=1).astype(np.int64)
        inertia = float(np.sum(dists_sq[row_idx, labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
    return best_labels


def dbscan_fit(X, eps, min_pts=5):
    """Density-Based Spatial Clustering of Applications with Noise (Ester et al., 1996).
    X: (n, d) data matrix.
    eps: neighborhood radius (Euclidean distance <= eps).
    min_pts: minimum points (including self) required for a core point.
    Returns 1-D int64 labels array of length n, with -1 for noise points.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    D_sq = pairwise_sq_dists(X)
    eps_sq = float(eps) ** 2
    neighbors = [np.flatnonzero(D_sq[i] <= eps_sq) for i in range(n)]

    labels = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors[i]
        if len(nbrs) < min_pts:
            continue
        labels[i] = cluster_id
        in_queue = np.zeros(n, dtype=bool)
        in_queue[i] = True
        in_queue[nbrs] = True
        queue = deque(int(p) for p in nbrs if p != i)
        while queue:
            q = queue.popleft()
            if not visited[q]:
                visited[q] = True
                q_nbrs = neighbors[q]
                if len(q_nbrs) >= min_pts:
                    for r in q_nbrs:
                        if not in_queue[r]:
                            in_queue[r] = True
                            queue.append(int(r))
            if labels[q] == -1:
                labels[q] = cluster_id
        cluster_id += 1
    return labels


def agglomerative_ward(X, n_clusters):
    """Bottom-up hierarchical clustering using exact Ward variance-increase linkage:
        delta(A, B) = (n_A * n_B) / (n_A + n_B) * ||mu_A - mu_B||^2
    Returns 1-D int64 cluster labels in 0..n_clusters-1.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n_clusters >= n:
        return np.arange(n, dtype=np.int64)

    means = X.copy()
    sizes = np.ones(n, dtype=np.float64)
    alive = np.ones(n, dtype=bool)
    members = [[i] for i in range(n)]

    W = 0.5 * pairwise_sq_dists(X)
    np.fill_diagonal(W, np.inf)

    for _ in range(n - int(n_clusters)):
        flat = int(np.argmin(W))
        a, b = divmod(flat, n)
        na, nb = sizes[a], sizes[b]
        new_n = na + nb
        means[a] = (na * means[a] + nb * means[b]) / new_n
        sizes[a] = new_n
        members[a].extend(members[b])
        members[b] = []
        alive[b] = False

        W[b, :] = np.inf
        W[:, b] = np.inf
        diff = means - means[a]
        sq = np.sum(diff * diff, axis=1)
        costs = (sizes[a] * sizes) / (sizes[a] + sizes) * sq
        costs[~alive] = np.inf
        costs[a] = np.inf
        W[a, :] = costs
        W[:, a] = costs

    labels = np.empty(n, dtype=np.int64)
    cid = 0
    for k in range(n):
        if alive[k]:
            labels[members[k]] = cid
            cid += 1
    return labels


def spectral_cluster(X, n_clusters, gamma=10.0, seed=0):
    """Normalized Spectral Clustering (Ng, Jordan & Weiss, 2002):
    1. Build RBF affinity W_ij = exp(-gamma * ||x_i - x_j||^2) with zero diagonal.
    2. Compute normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2}.
    3. Take the bottom n_clusters eigenvectors of L_sym, row-normalize to unit L2 norm.
    4. Partition the normalized rows with k-Means++.
    Returns 1-D int64 cluster labels in 0..n_clusters-1.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    W = np.exp(-float(gamma) * pairwise_sq_dists(X))
    np.fill_diagonal(W, 0.0)
    deg = np.sum(W, axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    S = (W * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    L_sym = np.eye(n, dtype=np.float64) - S
    L_sym = 0.5 * (L_sym + L_sym.T)

    _, evecs = np.linalg.eigh(L_sym)
    U = evecs[:, :int(n_clusters)]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    T = U / np.maximum(norms, 1e-12)
    return _kmeans_pp_cluster(T, int(n_clusters), seed=seed)
