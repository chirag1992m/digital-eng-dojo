import numpy as np


class _Tree:
    """Greedy MSE regression tree. importance_ accumulates each feature's in-sample variance reduction."""

    def __init__(self, max_depth=8, min_leaf=2, max_features=None, rng=None):
        self.max_depth, self.min_leaf, self.max_features, self.rng = max_depth, min_leaf, max_features, rng

    def fit(self, X, y):
        self.importance_ = np.zeros(X.shape[1])
        self.root_ = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        n, d = X.shape
        if depth >= self.max_depth or n < 2 * self.min_leaf or np.ptp(y) < 1e-12:
            return float(np.mean(y))
        feats = np.arange(d) if self.max_features is None else self.rng.choice(d, size=self.max_features, replace=False)
        yc = y - np.mean(y)
        nl = np.arange(1, n, dtype=np.float64)
        best = (1e-12, None, None)
        for j in feats:
            o = np.argsort(X[:, j], kind="mergesort")
            xs = X[o, j]
            ok = (xs[1:] > xs[:-1]) & (nl >= self.min_leaf) & (n - nl >= self.min_leaf)
            if np.any(ok):
                gain = np.where(ok, np.cumsum(yc[o])[:-1] ** 2 * n / (nl * (n - nl)), -1.0)
                i = int(np.argmax(gain))
                if gain[i] > best[0]:
                    best = (float(gain[i]), int(j), 0.5 * (xs[i] + xs[i + 1]))
        gain, j, thr = best
        if j is None:
            return float(np.mean(y))
        self.importance_[j] += gain
        left = X[:, j] <= thr
        return (j, thr, self._grow(X[left], y[left], depth + 1), self._grow(X[~left], y[~left], depth + 1))

    def _walk(self, node, X, idx, out):
        if not isinstance(node, tuple):
            out[idx] = node
            return
        j, thr, lo, hi = node
        left = X[idx, j] <= thr
        self._walk(lo, X, idx[left], out)
        self._walk(hi, X, idx[~left], out)

    def predict(self, X):
        out = np.empty(len(X))
        self._walk(self.root_, X, np.arange(len(X)), out)
        return out


class Forest:
    """Average of trees."""

    def __init__(self, trees):
        self.trees = trees

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees], axis=0)


class Boosted:
    """init + lr * sum of trees."""

    def __init__(self, init, trees, lr):
        self.init, self.trees, self.lr = init, trees, lr

    def predict(self, X):
        return self.init + self.lr * np.sum([t.predict(X) for t in self.trees], axis=0)


def fit_random_forest(X, y, n_trees=20, seed=0):
    """Random forest: every tree sees its own bootstrap sample and a random feature subset per split."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        rows = rng.integers(0, n, size=n)
        tree = _Tree(max_depth=10, min_leaf=2, max_features=max(1, d // 2), rng=rng)
        trees.append(tree.fit(X[rows], y[rows]))
    return Forest(trees)


def rank_feature_importances(forest, X_val, y_val, seed=0):
    """Importance score per feature for a fitted forest (higher = more useful). Shape (d,)."""
    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.float64)
    rng = np.random.default_rng(seed)
    base = np.mean((forest.predict(X_val) - y_val) ** 2)
    scores = np.zeros(X_val.shape[1])
    for j in range(X_val.shape[1]):
        for _ in range(5):
            X_perm = X_val.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            scores[j] += np.mean((forest.predict(X_perm) - y_val) ** 2) - base
    return scores / 5.0


def fit_gbdt_regressor(X, y, n_trees=30, lr=0.15):
    """Gradient boosting for squared error with shrinkage lr."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    init = float(np.mean(y))
    pred = np.full(len(y), init)
    trees = []
    for _ in range(n_trees):
        tree = _Tree(max_depth=3, min_leaf=3).fit(X, y - pred)
        pred += lr * tree.predict(X)
        trees.append(tree)
    return Boosted(init, trees, lr)
