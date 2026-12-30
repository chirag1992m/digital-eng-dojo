import math
import numpy as np
from cml_lab.utils import r2_score


def _resolve_max_features(max_features, d):
    if max_features is None:
        return d
    if max_features == "sqrt":
        return max(1, int(math.sqrt(d)))
    if isinstance(max_features, float):
        if 0.0 < max_features <= 1.0:
            return max(1, min(d, int(round(max_features * d))))
        return max(1, min(d, int(max_features)))
    return max(1, min(d, int(max_features)))


class _RegNode:
    __slots__ = ("value", "feature", "threshold", "left", "right")

    def __init__(self, value):
        self.value = float(value)
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None


class DecisionTreeRegressor:
    """Fast MSE regression tree with optional node-level feature subsampling."""

    def __init__(self, max_depth=8, min_samples_leaf=2, max_features=None, seed=0):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = seed
        self.root_ = None

    def _best_split(self, X, y, m_try, rng):
        n, d = X.shape
        if n < 2 * self.min_samples_leaf:
            return None, None, 0.0
        yc = y - float(np.mean(y))
        if float(np.dot(yc, yc)) <= 1e-12:
            return None, None, 0.0

        feats = rng.choice(d, size=m_try, replace=False) if m_try < d else np.arange(d)
        n_left = np.arange(1, n, dtype=np.float64)
        n_right = float(n) - n_left
        leaf_ok = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)

        best_feat = None
        best_thresh = None
        best_gain = 0.0

        for j in feats:
            col = X[:, j]
            order = np.argsort(col, kind="mergesort")
            xs = col[order]
            valid = (xs[1:] > xs[:-1] + 1e-12) & leaf_ok
            if not np.any(valid):
                continue
            s_left = np.cumsum(yc[order])[:-1]
            sl = s_left[valid]
            nl = n_left[valid]
            nr = n_right[valid]
            gains = (sl * sl * float(n)) / (nl * nr)
            idx = int(np.argmax(gains))
            gain = float(gains[idx])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = int(j)
                vpos = int(np.flatnonzero(valid)[idx])
                best_thresh = float(0.5 * (xs[vpos] + xs[vpos + 1]))

        return best_feat, best_thresh, best_gain

    def _build(self, X, y, depth, m_try, rng):
        node = _RegNode(value=float(np.mean(y)))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node
        feat, thresh, gain = self._best_split(X, y, m_try, rng)
        if feat is None or gain <= 1e-12:
            return node
        left_mask = X[:, feat] <= thresh
        if not np.any(left_mask) or np.all(left_mask):
            return node
        node.feature = feat
        node.threshold = thresh
        node.left = self._build(X[left_mask], y[left_mask], depth + 1, m_try, rng)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1, m_try, rng)
        return node

    def fit(self, X, y):
        """Fit regression tree using vectorized O(n log n) centered-cumsum MSE splits."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = self.seed if isinstance(self.seed, np.random.Generator) else np.random.default_rng(self.seed)
        m_try = _resolve_max_features(self.max_features, X.shape[1])
        self.root_ = self._build(X, y, depth=0, m_try=m_try, rng=rng)
        return self

    def _fill_pred(self, node, X, idx, out):
        if node.left is None:
            out[idx] = node.value
            return
        go_left = X[idx, node.feature] <= node.threshold
        if np.any(go_left):
            self._fill_pred(node.left, X, idx[go_left], out)
        if np.any(~go_left):
            self._fill_pred(node.right, X, idx[~go_left], out)

    def predict(self, X):
        """Return 1-D float64 array of leaf-mean predictions."""
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        if len(X) > 0:
            self._fill_pred(self.root_, X, np.arange(len(X)), out)
        return out


class RandomForestRegressor:
    """Bootstrap-aggregated Random Forest regressor with Out-of-Bag (OOB) evaluation."""

    def __init__(self, n_estimators=40, max_depth=8, max_features="sqrt", seed=0, min_samples_leaf=2):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_features = max_features
        self.seed = int(seed)
        self.min_samples_leaf = int(min_samples_leaf)
        self.trees_ = []
        self.oob_masks_ = []
        self.oob_prediction_ = None
        self.oob_score_ = None

    def fit(self, X, y):
        """Fit n_estimators bootstrap trees and compute OOB predictions and OOB R^2."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        rng = np.random.default_rng(self.seed)

        self.trees_ = []
        self.oob_masks_ = []
        oob_sum = np.zeros(n, dtype=np.float64)
        oob_count = np.zeros(n, dtype=np.int64)

        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)
            in_bag = np.zeros(n, dtype=bool)
            in_bag[boot] = True
            oob_mask = ~in_bag

            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=tree_seed,
            ).fit(X[boot], y[boot])

            self.trees_.append(tree)
            self.oob_masks_.append(oob_mask)
            if np.any(oob_mask):
                oob_sum[oob_mask] += tree.predict(X[oob_mask])
                oob_count[oob_mask] += 1

        valid = oob_count > 0
        self.oob_prediction_ = np.full(n, np.nan, dtype=np.float64)
        self.oob_prediction_[valid] = oob_sum[valid] / oob_count[valid]
        self.oob_score_ = float(r2_score(y[valid], self.oob_prediction_[valid])) if np.any(valid) else 0.0
        return self

    def predict(self, X):
        """Return the average prediction across all trees in the forest."""
        X = np.asarray(X, dtype=np.float64)
        preds = np.mean([t.predict(X) for t in self.trees_], axis=0)
        return np.asarray(preds, dtype=np.float64)
