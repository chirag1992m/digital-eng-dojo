import math
import numpy as np
from cml_lab.utils import sigmoid


def xgb_leaf_weight(G, H, reg_lambda=1.0):
    """Optimal leaf value -G / (H + lambda) of the second-order objective G*w + 0.5*(H + lambda)*w^2."""
    # TODO 1: minimize G*w + 0.5*(H + reg_lambda)*w^2
    raise NotImplementedError


def xgb_split_gain(G_L, H_L, G_R, H_R, reg_lambda=1.0, gamma=0.0):
    """Loss reduction from splitting one leaf into (L, R), minus the per-leaf price gamma.
    Works elementwise on scalars or NumPy arrays.
    """
    # TODO 2: 0.5 * (left score + right score - parent score) - gamma, with score = G^2 / (H + reg_lambda)
    raise NotImplementedError


def best_xgb_split_hist(X_binned, g, h, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0, n_bins=None):
    """Best split over histogram bins: one pass to fill G/H histograms, then a scan over d * B bins.

    X_binned: (n, d) integer bin ids in 0..B-1. A split (j, b) sends rows with X_binned[:, j] <= b left.
    Both children need sum(h) >= min_child_weight, and the gain must be > 0.
    Returns (feature, bin, gain), or (None, None, 0.0) when no split qualifies.
    """
    # TODO 3: fill per-feature histograms of g and h, cumulative-sum them into G_L and H_L,
    #         score every (feature, bin), rule out children below min_child_weight, return the best
    raise NotImplementedError


class XGBoostBinary:
    """Binary classifier boosted with second-order trees on histogram-binned features."""

    def __init__(self, n_estimators=60, lr=0.15, max_depth=3, reg_lambda=1.0, gamma=0.0, n_bins=32, min_child_weight=1.0):
        self.n_estimators = int(n_estimators)
        self.lr = float(lr)
        self.max_depth = int(max_depth)
        self.reg_lambda = float(reg_lambda)
        self.gamma = float(gamma)
        self.n_bins = int(n_bins)
        self.min_child_weight = float(min_child_weight)
        self.init_ = 0.0
        self.edges_ = None
        self.trees_ = []

    def _bin(self, X):
        """Map each column to integer bins using the training quantile edges: bin = number of edges < x."""
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([np.searchsorted(self.edges_[j], X[:, j], side="left") for j in range(X.shape[1])])

    def _grow(self, Xb, g, h, depth):
        """Return ("leaf", value) or ("split", feature, bin, left, right)."""
        leaf = ("leaf", float(xgb_leaf_weight(np.sum(g), np.sum(h), self.reg_lambda)))
        if depth >= self.max_depth:
            return leaf
        j, b, _ = best_xgb_split_hist(Xb, g, h, self.reg_lambda, self.gamma, self.min_child_weight, self.n_bins)
        if j is None:
            return leaf
        go_left = Xb[:, j] <= b
        return (
            "split", j, b,
            self._grow(Xb[go_left], g[go_left], h[go_left], depth + 1),
            self._grow(Xb[~go_left], g[~go_left], h[~go_left], depth + 1),
        )

    def _tree_values(self, node, Xb):
        """Leaf value reached by every row of Xb."""
        if node[0] == "leaf":
            return np.full(len(Xb), node[1])
        _, j, b, left, right = node
        go_left = Xb[:, j] <= b
        out = np.empty(len(Xb))
        out[go_left] = self._tree_values(left, Xb[go_left])
        out[~go_left] = self._tree_values(right, Xb[~go_left])
        return out

    def fit(self, X, y):
        """Start at the log-odds of y, then add one Newton tree per round on g = p - y, h = p * (1 - p)."""
        # TODO 4: compute self.edges_ from training quantiles and self.init_ from the log-odds,
        #         then each round: p = sigmoid(F), g = p - y, h = p * (1 - p), grow a tree, F += lr * tree values
        raise NotImplementedError

    def decision_function(self, X):
        """Log-odds init + lr * sum of tree values."""
        Xb = self._bin(X)
        F = np.full(len(Xb), self.init_)
        for tree in self.trees_:
            F = F + self.lr * self._tree_values(tree, Xb)
        return F

    def predict_proba(self, X):
        """1-D array of P(y = 1 | x)."""
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        """1-D int64 labels in {0, 1}."""
        return (self.predict_proba(X) >= 0.5).astype(np.int64)
