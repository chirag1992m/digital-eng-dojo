import numpy as np
from cml_lab.utils import pairwise_sq_dists


def pairwise_distance(A, B, metric="euclidean"):
    """Pairwise distance matrix of shape (len(A), len(B)).
    Supports metric in {"euclidean", "manhattan", "cosine"}.
    """
    # TODO 1: implement Euclidean (via pairwise_sq_dists), Manhattan (L1), and Cosine (1 - cos_sim)
    raise NotImplementedError


def knn_predict(X_train, y_train, X_test, k=5, weights="uniform", metric="euclidean"):
    """k-Nearest Neighbors classifier returning predicted labels of shape (len(X_test),).
    Supports weights in {"uniform", "distance"} and metric in {"euclidean", "manhattan", "cosine"}.
    """
    # TODO 2: find k nearest neighbors per test row, apply uniform or 1/d weights, return winning class
    raise NotImplementedError


def distance_concentration(X):
    """Mean ratio d_min / d_max of nearest-to-farthest non-self Euclidean neighbor across points in X."""
    # TODO 3: compute pairwise Euclidean distances, mask self-diagonal, return mean(d_min / d_max)
    raise NotImplementedError
