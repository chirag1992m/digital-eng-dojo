import numpy as np


def _impurity_from_counts(counts, total, criterion):
    p = counts / total
    if criterion == "gini":
        return 1.0 - np.sum(p * p, axis=-1)
    if criterion == "entropy":
        safe_p = np.where(p > 0.0, p, 1.0)
        terms = np.where(p > 0.0, p * np.log2(safe_p), 0.0)
        return np.maximum(0.0, -np.sum(terms, axis=-1))
    raise ValueError(f"Unknown criterion: {criterion}")


def gini_impurity(y):
    """Gini impurity 1 - sum_k p_k^2 for a 1-D array of discrete class labels.
    Returns 0.0 for empty or pure arrays.
    """
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    p = counts / float(arr.size)
    return float(1.0 - np.sum(p * p))


def entropy_impurity(y):
    """Shannon entropy -sum_k p_k log2(p_k) (in bits) for a 1-D array of discrete class labels.
    Returns 0.0 for empty or pure arrays.
    """
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    if len(counts) <= 1:
        return 0.0
    p = counts / float(arr.size)
    return float(-np.sum(p * np.log2(p)))


def best_split_classification(X, y, criterion="gini", min_samples_leaf=1):
    """Find the best axis-aligned split (feature, threshold, gain) in O(d * n log n) time.
    Uses sorted prefix sums of class counts rather than an O(n^2) nested loop.
    Never splits between identical feature values, and enforces min_samples_leaf on both sides.
    Returns (None, None, 0.0) if no valid split improves impurity.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n, d = X.shape
    if n < 2 * min_samples_leaf:
        return None, None, 0.0
    classes, y_idx = np.unique(y, return_inverse=True)
    k = len(classes)
    if k <= 1:
        return None, None, 0.0

    total_counts = np.bincount(y_idx, minlength=k).astype(np.float64)
    parent_imp = float(_impurity_from_counts(total_counts, float(n), criterion))
    n_left = np.arange(1, n, dtype=np.float64)
    n_right = float(n) - n_left
    leaf_ok = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)

    best_feat = None
    best_thresh = None
    best_gain = 0.0
    row_idx = np.arange(n)

    for j in range(d):
        col = X[:, j]
        order = np.argsort(col, kind="mergesort")
        x_sorted = col[order]
        valid = (x_sorted[1:] > x_sorted[:-1] + 1e-12) & leaf_ok
        if not np.any(valid):
            continue
        one_hot = np.zeros((n, k), dtype=np.float64)
        one_hot[row_idx, y_idx[order]] = 1.0
        left_counts = np.cumsum(one_hot, axis=0)[:-1]
        lc = left_counts[valid]
        rc = total_counts - lc
        nl = n_left[valid]
        nr = n_right[valid]
        imp_l = _impurity_from_counts(lc, nl[:, None], criterion)
        imp_r = _impurity_from_counts(rc, nr[:, None], criterion)
        weighted_imp = (nl * imp_l + nr * imp_r) / float(n)
        gains = parent_imp - weighted_imp
        idx = int(np.argmax(gains))
        gain = float(gains[idx])
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_feat = j
            vpos = int(np.flatnonzero(valid)[idx])
            best_thresh = float(0.5 * (x_sorted[vpos] + x_sorted[vpos + 1]))

    return best_feat, best_thresh, best_gain


class _CARTNode:
    __slots__ = ("proba", "node_risk", "feature", "threshold", "left", "right")

    def __init__(self, proba, node_risk):
        self.proba = proba
        self.node_risk = float(node_risk)
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None


class DecisionTreeClassifier:
    """CART decision tree classifier with Breiman's weakest-link cost-complexity pruning."""

    def __init__(self, max_depth=5, min_samples_leaf=1, ccp_alpha=0.0, criterion="gini"):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.ccp_alpha = float(ccp_alpha)
        self.criterion = criterion
        self.root_ = None
        self.classes_ = None

    def _build(self, X, y_idx, depth, n_total, n_classes):
        n = len(y_idx)
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        proba = counts / float(n)
        imp = float(_impurity_from_counts(counts, float(n), self.criterion))
        node = _CARTNode(proba=proba, node_risk=(n / float(n_total)) * imp)

        if depth >= self.max_depth or imp <= 1e-12 or n < 2 * self.min_samples_leaf:
            return node

        feat, thresh, gain = best_split_classification(
            X, y_idx, criterion=self.criterion, min_samples_leaf=self.min_samples_leaf
        )
        if feat is None or gain <= 1e-12:
            return node

        left_mask = X[:, feat] <= thresh
        if not np.any(left_mask) or np.all(left_mask):
            return node

        node.feature = feat
        node.threshold = thresh
        node.left = self._build(X[left_mask], y_idx[left_mask], depth + 1, n_total, n_classes)
        node.right = self._build(X[~left_mask], y_idx[~left_mask], depth + 1, n_total, n_classes)
        return node

    def _prune(self):
        while True:
            best_node = None
            best_alpha = float("inf")

            def _scan(node):
                nonlocal best_node, best_alpha
                if node.left is None:
                    return node.node_risk, 1
                r_l, leaves_l = _scan(node.left)
                r_r, leaves_r = _scan(node.right)
                sub_risk = r_l + r_r
                sub_leaves = leaves_l + leaves_r
                eff_alpha = (node.node_risk - sub_risk) / float(sub_leaves - 1)
                if eff_alpha < best_alpha:
                    best_alpha = eff_alpha
                    best_node = node
                return sub_risk, sub_leaves

            _scan(self.root_)
            if best_node is None or best_alpha > self.ccp_alpha + 1e-12:
                break
            best_node.left = None
            best_node.right = None
            best_node.feature = None
            best_node.threshold = None

    def fit(self, X, y):
        """Grow the full CART tree up to max_depth, then prune subtrees using ccp_alpha."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.root_ = self._build(X, y_idx, depth=0, n_total=len(y), n_classes=len(self.classes_))
        if self.ccp_alpha > 0.0:
            self._prune()
        return self

    def _fill_proba(self, node, X, idx, out):
        if node.left is None:
            out[idx] = node.proba
            return
        go_left = X[idx, node.feature] <= node.threshold
        if np.any(go_left):
            self._fill_proba(node.left, X, idx[go_left], out)
        if np.any(~go_left):
            self._fill_proba(node.right, X, idx[~go_left], out)

    def predict_proba(self, X):
        """Return (n, K) float64 class probability matrix aligned with self.classes_."""
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((len(X), len(self.classes_)), dtype=np.float64)
        if len(X) > 0:
            self._fill_proba(self.root_, X, np.arange(len(X)), out)
        return out

    def predict(self, X):
        """Return 1-D array of predicted class labels."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def n_leaves(self):
        """Return the number of leaf nodes in the fitted tree."""
        def _count(node):
            if node is None:
                return 0
            if node.left is None:
                return 1
            return _count(node.left) + _count(node.right)
        return _count(self.root_)
