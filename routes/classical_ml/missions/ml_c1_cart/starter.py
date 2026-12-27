import numpy as np


def gini_impurity(y):
    """Gini impurity 1 - sum_k p_k^2 for a 1-D array of discrete class labels.
    Returns 0.0 for empty or pure arrays.
    """
    # TODO 1: compute class proportions and return 1 - sum(p^2)
    raise NotImplementedError


def entropy_impurity(y):
    """Shannon entropy -sum_k p_k log2(p_k) (in bits) for a 1-D array of discrete class labels.
    Returns 0.0 for empty or pure arrays.
    """
    # TODO 2: compute class proportions and return base-2 entropy without log(0) warnings
    raise NotImplementedError


def best_split_classification(X, y, criterion="gini", min_samples_leaf=1):
    """Find the best axis-aligned split (feature, threshold, gain) in O(d * n log n) time.
    Uses sorted prefix sums of class counts rather than an O(n^2) nested loop.
    Never splits between identical feature values, and enforces min_samples_leaf on both sides.
    Returns (None, None, 0.0) if no valid split improves impurity.
    """
    # TODO 3: sort each feature once, accumulate prefix class counts, and pick max impurity gain
    raise NotImplementedError


class DecisionTreeClassifier:
    """CART decision tree classifier with Breiman's weakest-link cost-complexity pruning."""

    def __init__(self, max_depth=5, min_samples_leaf=1, ccp_alpha=0.0, criterion="gini"):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.ccp_alpha = float(ccp_alpha)
        self.criterion = criterion
        self.root_ = None
        self.classes_ = None

    def fit(self, X, y):
        """Grow the full CART tree up to max_depth, then prune subtrees using ccp_alpha."""
        # TODO 4: recursively build nodes storing node_risk = (n_t / N) * impurity(t),
        # then run bottom-up weakest-link pruning while R(t) - R(T_t) <= ccp_alpha * (|T_t| - 1)
        raise NotImplementedError

    def predict_proba(self, X):
        """Return (n, K) float64 class probability matrix aligned with self.classes_."""
        # TODO 5: route samples through the tree to leaf class probabilities
        raise NotImplementedError

    def predict(self, X):
        """Return 1-D array of predicted class labels."""
        # TODO 6: take argmax over predict_proba and map through self.classes_
        raise NotImplementedError

    def n_leaves(self):
        """Return the number of leaf nodes in the fitted tree."""
        raise NotImplementedError
