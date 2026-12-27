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

    aucs = []
    for tr, va in _stratified_splits(y, k_folds, seed):
        # Select top_k features strictly inside each training fold (no label leakage!)
        X_tr_all = X[tr]
        y_tr = y[tr]
        yc = (y_tr - np.mean(y_tr)).astype(np.float64)
        Xc = X_tr_all - np.mean(X_tr_all, axis=0)
        denom = np.sqrt(np.sum(Xc * Xc, axis=0) * float(np.sum(yc * yc))) + 1e-12
        corrs = np.abs(Xc.T @ yc) / denom
        top_idx = np.argsort(-corrs)[:top_k]

        X_tr_sel = X[tr][:, top_idx]
        X_va_sel = X[va][:, top_idx]
        mu = np.mean(X_tr_sel, axis=0)
        sd = np.where(np.std(X_tr_sel, axis=0) < 1e-12, 1.0, np.std(X_tr_sel, axis=0))
        X_tr = (X_tr_sel - mu) / sd
        X_va = (X_va_sel - mu) / sd
        y_signed = 2.0 * y_tr - 1.0
        w = np.linalg.solve(X_tr.T @ X_tr + 2.0 * np.eye(len(top_idx)), X_tr.T @ y_signed)
        scores = X_va @ w
        aucs.append(roc_auc_exact(y[va], scores))
    return float(np.mean(aucs))


def evaluate_patient_model(X, y, groups, k_folds=5, seed=0):
    """Cross-validated 3-NN ROC-AUC for repeated-visit patient data using GroupKFold."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    g = np.asarray(groups)
    n = len(y)

    # Balanced GroupKFold: keep all visits of each patient in the same fold
    uniq = np.unique(g)
    members = [(np.where(g == u)[0], u) for u in uniq]
    members.sort(key=lambda item: (-len(item[0]), item[1]))
    folds = [[] for _ in range(k_folds)]
    counts = [0] * k_folds
    for idxs, _ in members:
        tgt = int(np.argmin(counts))
        folds[tgt].extend(idxs.tolist())
        counts[tgt] += len(idxs)
    all_idx = np.arange(n, dtype=np.int64)

    aucs = []
    for f in range(k_folds):
        va = np.array(sorted(folds[f]), dtype=np.int64)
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
    """Choose the operating probability threshold minimizing expected FP/FN cost."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    grid = np.linspace(0.01, 0.99, 99)
    best_t = 0.5
    best_cost = float("inf")
    for t in grid:
        pred = (p >= t).astype(np.int64)
        fp = float(np.sum((y == 0) & (pred == 1)))
        fn = float(np.sum((y == 1) & (pred == 0)))
        cost = float(cost_fp) * fp + float(cost_fn) * fn
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t
