import math
import numpy as np
from cml_lab.utils import pairwise_sq_dists


def mahalanobis_distance(X, mean, cov, reg=1e-6):
    """Regularized Mahalanobis distance sqrt((x - mean)^T (cov + reg*I)^-1 (x - mean)).

    X: (n, d) array (or 1-D (d,) array).
    mean: (d,) mean vector.
    cov: (d, d) covariance matrix.
    Returns 1-D float64 array of shape (n,) (or float if X is 1-D).
    """
    # TODO 1: solve (cov + reg * I) @ Z = (X - mean).T and return sqrt(max(0, sum((X - mean).T * Z)))
    raise NotImplementedError


def local_outlier_factor(X, k=10):
    """Exact Local Outlier Factor (Breunig et al., 2000) for every row in X.

    Steps:
      1. Pairwise Euclidean distance matrix (excluding self).
      2. k-nearest neighbors N_k(p) and k-distance k_dist(p) for each point p.
      3. Reachability distance reach(p, o) = max(k_dist(o), dist(p, o)).
      4. Local reachability density lrd(p) = 1 / mean_{o in N_k(p)} reach(p, o).
      5. LOF(p) = mean_{o in N_k(p)} lrd(o) / lrd(p).
    Returns 1-D float64 array of shape (n,).
    """
    # TODO 2: implement exact k-distance, reachability distance, lrd, and LOF
    raise NotImplementedError


def c_factor(n):
    """Average path length of unsuccessful search in a Binary Search Tree of size n.

    n <= 1 -> 0.0; n == 2 -> 1.0; n > 2 -> 2*(ln(n - 1) + 0.5772156649) - 2*(n - 1)/n.
    """
    # TODO 3: return harmonic adjustment c(n)
    raise NotImplementedError


class IsolationForest:
    """Isolation Forest (Liu, Ting & Zhou, 2008) using random axis-aligned split trees."""

    def __init__(self, n_trees=80, max_samples=128, seed=0):
        self.n_trees = int(n_trees)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.trees_ = []
        self.psi_ = 0

    def fit(self, X):
        """Fit `n_trees` isolation trees on random subsamples of size min(max_samples, len(X))."""
        # TODO 4: subsample psi points per tree and grow recursive random axis-aligned trees
        #         up to max_depth = ceil(log2(max(psi, 2)))
        raise NotImplementedError

    def average_path_length(self, X):
        """Mean isolation path length E[h(x)] across all trees (shape (n,))."""
        # TODO 5: traverse every tree adding c_factor(leaf_size) at leaves, then average across trees
        raise NotImplementedError

    def score(self, X):
        """Anomaly score s(x, psi) = 2^(-E[h(x)] / c(psi)) in (0, 1]; higher means more anomalous."""
        # TODO 6: transform average_path_length(X) using c_factor(self.psi_)
        raise NotImplementedError
