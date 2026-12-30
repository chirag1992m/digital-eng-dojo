import math
import numpy as np
from cml_lab.utils import r2_score


class DecisionTreeRegressor:
    """Fast MSE regression tree with optional node-level feature subsampling."""

    def __init__(self, max_depth=8, min_samples_leaf=2, max_features=None, seed=0):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = seed
        self.root_ = None

    def fit(self, X, y):
        """Fit regression tree using vectorized O(n log n) centered-cumsum MSE splits.
        When max_features is set (int, float fraction, or 'sqrt'), sample a fresh random
        subset of features at every internal node.
        """
        # TODO 1: grow the regression tree recursively using centered prefix sums for MSE reduction
        raise NotImplementedError

    def predict(self, X):
        """Return 1-D float64 array of leaf-mean predictions."""
        # TODO 2: route samples to leaves and return predicted values
        raise NotImplementedError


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
        """Fit n_estimators bootstrap trees and compute OOB predictions and OOB R^2.
        Stores:
          - self.trees_: list of fitted DecisionTreeRegressor objects
          - self.oob_masks_: list of boolean masks (True where row i was NOT in tree b's bootstrap)
          - self.oob_prediction_: 1-D float64 OOB prediction per training row
          - self.oob_score_: OOB R^2 evaluated over rows with at least one OOB tree
        """
        # TODO 3: draw bootstrap samples, fit trees with max_features, accumulate OOB predictions & OOB R^2
        raise NotImplementedError

    def predict(self, X):
        """Return the average prediction across all trees in the forest."""
        # TODO 4: average tree.predict(X) across self.trees_
        raise NotImplementedError
