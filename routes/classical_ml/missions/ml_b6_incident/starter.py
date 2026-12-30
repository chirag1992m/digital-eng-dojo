"""An ML evaluation pipeline reported 0.85 AUC in dev and collapsed in prod. Nothing crashed. Find & fix 3 silent bugs."""
import numpy as np
from cml_lab.utils import pairwise_sq_dists, roc_auc_exact


def _stratified_splits(y, k_folds, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k_folds)]
    offset = 0
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        for i, v in enumerate(idx):
            folds[(offset + i) % k_folds].append(int(v))
        offset = (offset + len(idx)) % k_folds
    all_idx = np.arange(len(y), dtype=np.int64)
    out = []
    for f in range(k_folds):
        va = np.array(sorted(folds[f]), dtype=np.int64)
        mask = np.ones(len(y), dtype=bool)
        mask[va] = False
        out.append((all_idx[mask], va))
    return out


def cv_feature_selected_auc(X, y, top_k=10, k_folds=5, seed=0):
    """Cross-validated ROC-AUC of a ridge linear classifier after selecting top_k correlated features."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    yc = (y - np.mean(y)).astype(np.float64)
    Xc = X - np.mean(X, axis=0)
    denom = np.sqrt(np.sum(Xc * Xc, axis=0) * float(np.sum(yc * yc))) + 1e-12
    corrs = np.abs(Xc.T @ yc) / denom
    top_idx = np.argsort(-corrs)[:top_k]
    X_sel = X[:, top_idx]

    aucs = []
    for tr, va in _stratified_splits(y, k_folds, seed):
        mu = np.mean(X_sel[tr], axis=0)
        sd = np.where(np.std(X_sel[tr], axis=0) < 1e-12, 1.0, np.std(X_sel[tr], axis=0))
        X_tr = (X_sel[tr] - mu) / sd
        X_va = (X_sel[va] - mu) / sd
        y_signed = 2.0 * y[tr] - 1.0
        w = np.linalg.solve(X_tr.T @ X_tr + 2.0 * np.eye(top_k), X_tr.T @ y_signed)
        scores = X_va @ w
        aucs.append(roc_auc_exact(y[va], scores))
    return float(np.mean(aucs))


def evaluate_patient_model(X, y, groups, k_folds=5, seed=0):
    """Cross-validated 3-NN ROC-AUC for repeated-visit patient data."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    blocks = np.array_split(perm, k_folds)
    all_idx = np.arange(n, dtype=np.int64)

    aucs = []
    for va in blocks:
        mask = np.ones(n, dtype=bool)
        mask[va] = False
        tr = all_idx[mask]
        d2 = pairwise_sq_dists(X[va], X[tr])
        k_nn = min(3, len(tr))
        nn = np.argpartition(d2, k_nn - 1, axis=1)[:, :k_nn]
        probs = np.mean(y[tr][nn], axis=1)
        aucs.append(roc_auc_exact(y[va], probs))
    return float(np.mean(aucs))


def pick_best_threshold(y_true, probs, cost_fp=1.0, cost_fn=20.0):
    """Choose the operating probability threshold on a validation set for asymmetric FP/FN costs."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    grid = np.linspace(0.01, 0.99, 99)
    best_t = 0.5
    best_acc = -1.0
    for t in grid:
        pred = (p >= t).astype(np.int64)
        acc = float(np.mean(pred == y))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t
