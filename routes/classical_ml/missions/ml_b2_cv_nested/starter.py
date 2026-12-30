import numpy as np
from cml_lab.utils import accuracy


def stratified_kfold_indices(y, k=5, seed=0):
    """Stratified K-fold splits preserving exact class proportions in every fold.

    Returns a list of k (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    # TODO 1: shuffle indices within each class with default_rng(seed) and distribute evenly across k folds
    raise NotImplementedError


def group_kfold_indices(groups, k=5):
    """Group K-fold splits so no group ever appears in both train and validation.

    Returns a list of k (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    # TODO 2: sort unique groups by descending size and greedily assign each group to the smallest fold
    raise NotImplementedError


def walk_forward_splits(n, n_splits=5, min_train=20):
    """Strictly chronological expanding-window splits for a sequence of length n.

    Each split satisfies len(train_idx) >= min_train and max(train_idx) < min(val_idx).
    Returns a list of n_splits (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    # TODO 3: partition [min_train, n) into n_splits contiguous validation blocks, training on [0, block_start)
    raise NotImplementedError


def nested_cv_evaluate(X, y, param_grid, fit_predict_fn, outer_k=5, inner_k=4, seed=0):
    """Compare honest nested CV against optimistic flat CV over param_grid.

    fit_predict_fn(X_tr, y_tr, X_va, param) -> 1-D array of predicted class labels for X_va.
    Scores predictions with accuracy(y_va, y_pred).

    Returns (nested_score, optimistic_flat_score, chosen_params) where:
      - nested_score: mean outer-fold accuracy when param is selected on inner folds only.
      - optimistic_flat_score: best mean outer-fold accuracy across param_grid (flat CV).
      - chosen_params: list of length outer_k containing the inner-selected param per outer fold.
    """
    # TODO 4: run flat CV across outer_splits for optimistic_flat_score, then inner-select per outer fold for nested_score
    raise NotImplementedError
