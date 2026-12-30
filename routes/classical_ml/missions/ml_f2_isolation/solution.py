import math
import numpy as np
from cml_lab.utils import pairwise_sq_dists

EULER_MASCHERONI = 0.5772156649


def mahalanobis_distance(X, mean, cov, reg=1e-6):
    """Regularized Mahalanobis distance sqrt((x - mean)^T (cov + reg*I)^-1 (x - mean)).

    X: (n, d) array (or 1-D (d,) array).
    mean: (d,) mean vector.
    cov: (d, d) covariance matrix.
    Returns 1-D float64 array of shape (n,) (or float if X is 1-D).
    """
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = np.atleast_2d(arr)
    mu = np.asarray(mean, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    d = cov_arr.shape[0]
    diff = X2 - mu
    cov_reg = cov_arr + float(reg) * np.eye(d, dtype=np.float64)
    sol = np.linalg.solve(cov_reg, diff.T)
    sq = np.maximum(0.0, np.sum(diff.T * sol, axis=0))
    dist = np.sqrt(sq)
    return float(dist[0]) if is_1d else dist


def local_outlier_factor(X, k=10):
    """Exact Local Outlier Factor (Breunig et al., 2000) for every row in X."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    k_eff = min(int(k), n - 1)
    D = np.sqrt(pairwise_sq_dists(X))
    np.fill_diagonal(D, np.inf)
    nbrs = np.argpartition(D, k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(n)[:, None]
    nbr_dists = D[row_idx, nbrs]
    k_dist = np.max(nbr_dists, axis=1)
    reach = np.maximum(k_dist[nbrs], nbr_dists)
    lrd = 1.0 / np.maximum(np.mean(reach, axis=1), 1e-12)
    lof = np.mean(lrd[nbrs], axis=1) / lrd
    return lof


def c_factor(n):
    """Average path length of unsuccessful search in a Binary Search Tree of size n."""
    n = int(n)
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return float(2.0 * (math.log(n - 1.0) + EULER_MASCHERONI) - 2.0 * (n - 1.0) / n)


def _build_itree(X_sub, depth, max_depth, rng):
    n_sub = len(X_sub)
    if depth >= max_depth or n_sub <= 1:
        return (n_sub,)
    mins = np.min(X_sub, axis=0)
    maxs = np.max(X_sub, axis=0)
    valid = np.where(maxs > mins)[0]
    if len(valid) == 0:
        return (n_sub,)
    feat = int(valid[int(rng.integers(0, len(valid)))])
    thr = float(rng.uniform(mins[feat], maxs[feat]))
    left_mask = X_sub[:, feat] < thr
    if not np.any(left_mask) or np.all(left_mask):
        return (n_sub,)
    left = _build_itree(X_sub[left_mask], depth + 1, max_depth, rng)
    right = _build_itree(X_sub[~left_mask], depth + 1, max_depth, rng)
    return (feat, thr, left, right)


def _path_lengths_batch(node, X, depth=0):
    if len(node) == 1:
        return np.full(len(X), depth + c_factor(node[0]), dtype=np.float64)
    feat, thr, left, right = node
    out = np.empty(len(X), dtype=np.float64)
    go_left = X[:, feat] < thr
    if np.any(go_left):
        out[go_left] = _path_lengths_batch(left, X[go_left], depth + 1)
    if np.any(~go_left):
        out[~go_left] = _path_lengths_batch(right, X[~go_left], depth + 1)
    return out


class IsolationForest:
    """Isolation Forest (Liu, Ting & Zhou, 2008) using random axis-aligned split trees."""

    def __init__(self, n_trees=80, max_samples=128, seed=0):
        self.n_trees = int(n_trees)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.trees_ = []
        self.psi_ = 0

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        self.psi_ = min(self.max_samples, n)
        max_depth = int(math.ceil(math.log2(max(self.psi_, 2))))
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, size=self.psi_, replace=False)
            self.trees_.append(_build_itree(X[idx], 0, max_depth, rng))
        return self

    def average_path_length(self, X):
        X = np.asarray(X, dtype=np.float64)
        total = np.zeros(len(X), dtype=np.float64)
        for tree in self.trees_:
            total += _path_lengths_batch(tree, X, 0)
        return total / float(len(self.trees_))

    def score(self, X):
        avg_h = self.average_path_length(X)
        cn = c_factor(self.psi_)
        if cn <= 0.0:
            return np.full(len(avg_h), 0.5, dtype=np.float64)
        return np.power(2.0, -avg_h / cn)
