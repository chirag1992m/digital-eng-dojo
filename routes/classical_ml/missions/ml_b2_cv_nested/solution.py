import numpy as np
from cml_lab.utils import accuracy


def stratified_kfold_indices(y, k=5, seed=0):
    """Stratified K-fold splits preserving exact class proportions in every fold.

    Returns a list of k (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    offset = 0
    for cls in np.unique(y):
        cls_idx = rng.permutation(np.where(y == cls)[0])
        for i, idx in enumerate(cls_idx):
            folds[(offset + i) % k].append(int(idx))
        offset = (offset + len(cls_idx)) % k
    all_idx = np.arange(n, dtype=np.int64)
    splits = []
    for f in range(k):
        val_idx = np.array(sorted(folds[f]), dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        splits.append((all_idx[mask], val_idx))
    return splits


def group_kfold_indices(groups, k=5):
    """Group K-fold splits so no group ever appears in both train and validation.

    Returns a list of k (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    g = np.asarray(groups)
    n = len(g)
    uniq = np.unique(g)
    group_members = [(np.where(g == u)[0], u) for u in uniq]
    group_members.sort(key=lambda item: (-len(item[0]), item[1]))
    folds = [[] for _ in range(k)]
    fold_counts = [0] * k
    for idxs, _ in group_members:
        target = int(np.argmin(fold_counts))
        folds[target].extend(idxs.tolist())
        fold_counts[target] += len(idxs)
    all_idx = np.arange(n, dtype=np.int64)
    splits = []
    for f in range(k):
        val_idx = np.array(sorted(folds[f]), dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        splits.append((all_idx[mask], val_idx))
    return splits


def walk_forward_splits(n, n_splits=5, min_train=20):
    """Strictly chronological expanding-window splits for a sequence of length n.

    Each split satisfies len(train_idx) >= min_train and max(train_idx) < min(val_idx).
    Returns a list of n_splits (train_idx, val_idx) tuples of 1-D int64 NumPy arrays.
    """
    if n - min_train < n_splits:
        raise ValueError("Not enough samples after min_train to form n_splits validation blocks")
    val_blocks = np.array_split(np.arange(min_train, n, dtype=np.int64), n_splits)
    splits = []
    for va in val_blocks:
        tr = np.arange(0, int(va[0]), dtype=np.int64)
        splits.append((tr, va.astype(np.int64)))
    return splits


def nested_cv_evaluate(X, y, param_grid, fit_predict_fn, outer_k=5, inner_k=4, seed=0):
    """Compare honest nested CV against optimistic flat CV over param_grid.

    fit_predict_fn(X_tr, y_tr, X_va, param) -> 1-D array of predicted class labels for X_va.
    Scores predictions with accuracy(y_va, y_pred).

    Returns (nested_score, optimistic_flat_score, chosen_params) where:
      - nested_score: mean outer-fold accuracy when param is selected on inner folds only.
      - optimistic_flat_score: best mean outer-fold accuracy across param_grid (flat CV).
      - chosen_params: list of length outer_k containing the inner-selected param per outer fold.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    outer_splits = stratified_kfold_indices(y, k=outer_k, seed=seed)

    # Optimistic flat CV: score every candidate across the outer splits and report the maximum
    flat_scores = []
    for param in param_grid:
        fold_acc = [
            accuracy(y[va], fit_predict_fn(X[tr], y[tr], X[va], param))
            for tr, va in outer_splits
        ]
        flat_scores.append(float(np.mean(fold_acc)))
    optimistic_flat_score = float(max(flat_scores))

    # Honest nested CV: select hyperparameters inside each outer training fold only
    outer_scores = []
    chosen_params = []
    for fold_i, (tr_out, va_out) in enumerate(outer_splits):
        X_tr_out, y_tr_out = X[tr_out], y[tr_out]
        inner_splits = stratified_kfold_indices(y_tr_out, k=inner_k, seed=seed + fold_i + 1)
        best_param = param_grid[0]
        best_inner = -1.0
        for param in param_grid:
            inner_acc = float(
                np.mean([
                    accuracy(y_tr_out[va_in], fit_predict_fn(X_tr_out[tr_in], y_tr_out[tr_in], X_tr_out[va_in], param))
                    for tr_in, va_in in inner_splits
                ])
            )
            if inner_acc > best_inner:
                best_inner = inner_acc
                best_param = param
        chosen_params.append(best_param)
        preds_out = fit_predict_fn(X_tr_out, y_tr_out, X[va_out], best_param)
        outer_scores.append(accuracy(y[va_out], preds_out))

    nested_score = float(np.mean(outer_scores))
    return nested_score, optimistic_flat_score, chosen_params
