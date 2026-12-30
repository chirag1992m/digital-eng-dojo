import math
import numpy as np
from cml_lab.utils import sigmoid


class _Node:
    __slots__ = ("value", "feature", "threshold", "left", "right")

    def __init__(self, value):
        self.value = float(value)
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None


class _RegTree:
    """Fast shallow MSE regression tree with optional custom leaf update callback leaf_fn(idx)."""

    def __init__(self, max_depth=3, min_samples_leaf=3):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.root_ = None

    def _best_split(self, X, target):
        n, d = X.shape
        if n < 2 * self.min_samples_leaf:
            return None, None, 0.0
        tc = target - float(np.mean(target))
        if float(np.dot(tc, tc)) <= 1e-12:
            return None, None, 0.0
        n_left = np.arange(1, n, dtype=np.float64)
        n_right = float(n) - n_left
        leaf_ok = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        best_feat, best_thresh, best_gain = None, None, 0.0
        for j in range(d):
            col = X[:, j]
            order = np.argsort(col, kind="mergesort")
            xs = col[order]
            valid = (xs[1:] > xs[:-1] + 1e-12) & leaf_ok
            if not np.any(valid):
                continue
            sl = np.cumsum(tc[order])[:-1][valid]
            gains = (sl * sl * float(n)) / (n_left[valid] * n_right[valid])
            i = int(np.argmax(gains))
            g = float(gains[i])
            if g > best_gain + 1e-12:
                best_gain = g
                best_feat = j
                vpos = int(np.flatnonzero(valid)[i])
                best_thresh = float(0.5 * (xs[vpos] + xs[vpos + 1]))
        return best_feat, best_thresh, best_gain

    def _build(self, X, target, idx, depth, leaf_fn):
        t_sub = target[idx]
        val = float(leaf_fn(idx)) if leaf_fn is not None else float(np.mean(t_sub))
        node = _Node(val)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        X_sub = X[idx]
        feat, thresh, gain = self._best_split(X_sub, t_sub)
        if feat is None or gain <= 1e-12:
            return node
        go_left = X_sub[:, feat] <= thresh
        if not np.any(go_left) or np.all(go_left):
            return node
        node.feature = feat
        node.threshold = thresh
        node.left = self._build(X, target, idx[go_left], depth + 1, leaf_fn)
        node.right = self._build(X, target, idx[~go_left], depth + 1, leaf_fn)
        return node

    def fit(self, X, target, leaf_fn=None):
        X = np.asarray(X, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        self.root_ = self._build(X, target, np.arange(len(target)), 0, leaf_fn)
        return self

    def _fill(self, node, X, idx, out):
        if node.left is None:
            out[idx] = node.value
            return
        go_left = X[idx, node.feature] <= node.threshold
        if np.any(go_left):
            self._fill(node.left, X, idx[go_left], out)
        if np.any(~go_left):
            self._fill(node.right, X, idx[~go_left], out)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        if len(X) > 0:
            self._fill(self.root_, X, np.arange(len(X)), out)
        return out


class GradientBoostingRegressor:
    """Gradient Boosted Decision Trees for regression with 'squared' or robust 'huber' loss."""

    def __init__(self, n_estimators=80, learning_rate=0.1, max_depth=3, loss="squared", huber_delta=1.5, subsample=1.0, seed=0):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.loss = loss
        self.huber_delta = float(huber_delta)
        self.subsample = float(subsample)
        self.seed = int(seed)
        self.init_ = 0.0
        self.trees_ = []

    def fit(self, X, y):
        """Fit stagewise regression trees to negative gradients of squared or Huber loss."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        if self.loss not in ("squared", "huber"):
            raise ValueError(f"Unknown loss: {self.loss}")

        self.init_ = float(np.median(y)) if self.loss == "huber" else float(np.mean(y))
        F = np.full(n, self.init_, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        delta = self.huber_delta

        for _ in range(self.n_estimators):
            if self.subsample < 1.0:
                k = max(4, int(round(self.subsample * n)))
                sub = rng.choice(n, size=k, replace=False)
                X_fit = X[sub]
                raw_err = y[sub] - F[sub]
            else:
                X_fit = X
                raw_err = y - F

            if self.loss == "squared":
                pseudo = raw_err
                leaf_fn = None
            else:
                pseudo = np.clip(raw_err, -delta, delta)

                def leaf_fn(leaf_idx, err=raw_err):
                    e = err[leaf_idx]
                    med = float(np.median(e))
                    return med + float(np.mean(np.clip(e - med, -delta, delta)))

            tree = _RegTree(max_depth=self.max_depth, min_samples_leaf=3).fit(X_fit, pseudo, leaf_fn=leaf_fn)
            F = F + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        """Return 1-D float64 regression predictions F_0 + lr * sum_m h_m(X)."""
        X = np.asarray(X, dtype=np.float64)
        pred = np.full(len(X), self.init_, dtype=np.float64)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        return pred


class GradientBoostingBinaryClassifier:
    """Gradient Boosted Binary Classifier minimizing binary log-loss with Newton leaf steps."""

    def __init__(self, n_estimators=80, learning_rate=0.1, max_depth=3):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.init_ = 0.0
        self.trees_ = []

    def fit(self, X, y):
        """Fit binary log-loss GBDT with log-odds initialization and Newton leaf values."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        self.init_ = math.log(p0 / (1.0 - p0))
        F = np.full(len(X), self.init_, dtype=np.float64)
        self.trees_ = []

        for _ in range(self.n_estimators):
            p = sigmoid(F)
            r = y - p
            w = p * (1.0 - p)

            def leaf_fn(leaf_idx, res=r, hes=w):
                return float(np.sum(res[leaf_idx]) / max(float(np.sum(hes[leaf_idx])), 1e-8))

            tree = _RegTree(max_depth=self.max_depth, min_samples_leaf=3).fit(X, r, leaf_fn=leaf_fn)
            F = F + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def decision_function(self, X):
        """Return 1-D float64 log-odds predictions F(X)."""
        X = np.asarray(X, dtype=np.float64)
        F = np.full(len(X), self.init_, dtype=np.float64)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        """Return 1-D float64 probabilities P(y = 1 | X)."""
        return np.asarray(sigmoid(self.decision_function(X)), dtype=np.float64)

    def predict(self, X):
        """Return 1-D int64 class labels in {0, 1}."""
        return (self.predict_proba(X) >= 0.5).astype(np.int64)
