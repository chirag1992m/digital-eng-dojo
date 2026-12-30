import math
import numpy as np
from cml_lab.utils import sigmoid


def xgb_leaf_weight(G, H, reg_lambda=1.0):
    """Optimal leaf value -G / (H + lambda) of the second-order objective G*w + 0.5*(H + lambda)*w^2."""
    return -G / (H + reg_lambda)


def xgb_split_gain(G_L, H_L, G_R, H_R, reg_lambda=1.0, gamma=0.0):
    """Loss reduction from splitting one leaf into (L, R), minus the per-leaf price gamma.
    Works elementwise on scalars or NumPy arrays.
    """
    left = G_L**2 / (H_L + reg_lambda)
    right = G_R**2 / (H_R + reg_lambda)
    parent = (G_L + G_R) ** 2 / (H_L + H_R + reg_lambda)
    return 0.5 * (left + right - parent) - gamma


def best_xgb_split_hist(X_binned, g, h, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0, n_bins=None):
    """Best split over histogram bins: one pass to fill G/H histograms, then a scan over d * B bins.

    X_binned: (n, d) integer bin ids in 0..B-1. A split (j, b) sends rows with X_binned[:, j] <= b left.
    Both children need sum(h) >= min_child_weight, and the gain must be > 0.
    Returns (feature, bin, gain), or (None, None, 0.0) when no split qualifies.
    """
    n, d = X_binned.shape
    B = int(np.max(X_binned)) + 1 if n_bins is None else int(n_bins)
    if n == 0 or B < 2:
        return None, None, 0.0
    flat = (X_binned + np.arange(d) * B).ravel()
    G_hist = np.bincount(flat, weights=np.repeat(g, d), minlength=d * B).reshape(d, B)
    H_hist = np.bincount(flat, weights=np.repeat(h, d), minlength=d * B).reshape(d, B)
    G_L = np.cumsum(G_hist, axis=1)[:, :-1]
    H_L = np.cumsum(H_hist, axis=1)[:, :-1]
    G_R = float(np.sum(g)) - G_L
    H_R = float(np.sum(h)) - H_L
    gains = xgb_split_gain(G_L, H_L, G_R, H_R, reg_lambda, gamma)
    allowed = (H_L >= min_child_weight) & (H_R >= min_child_weight)
    gains = np.where(allowed, gains, -np.inf)
    j, b = np.unravel_index(int(np.argmax(gains)), gains.shape)
    if not gains[j, b] > 1e-12:
        return None, None, 0.0
    return int(j), int(b), float(gains[j, b])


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
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        qs = np.arange(1, self.n_bins) / self.n_bins
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = self._bin(X)
        p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        self.init_ = math.log(p0 / (1.0 - p0))
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            p = sigmoid(F)
            g = p - y
            h = p * (1.0 - p)
            tree = self._grow(Xb, g, h, depth=0)
            F = F + self.lr * self._tree_values(tree, Xb)
            self.trees_.append(tree)
        return self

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
