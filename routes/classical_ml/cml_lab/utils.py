"""Pure Python + NumPy math, distance, and metric utilities for Classical ML (no scikit-learn/SciPy)."""
import numpy as np


def sigmoid(x):
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(np.clip(arr[~pos], -500.0, 0.0))
    out[~pos] = ez / (1.0 + ez)
    return float(out) if out.ndim == 0 else out


def log_sigmoid(x):
    arr = np.asarray(x, dtype=np.float64)
    out = -np.logaddexp(0.0, -arr)
    return float(out) if out.ndim == 0 else out


def logsumexp(a, axis=None, keepdims=False):
    arr = np.asarray(a, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(arr - m_safe), axis=axis, keepdims=True)
    out = m_safe + np.log(np.maximum(s, 1e-300))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return float(out) if out.ndim == 0 else out


def softmax(logits, axis=-1):
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def pairwise_sq_dists(A, B=None):
    """Exact pairwise squared Euclidean distance matrix, clamped at >= 0 against float roundoff."""
    A = np.asarray(A, dtype=np.float64)
    B = A if B is None else np.asarray(B, dtype=np.float64)
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(0.0, aa + bb - 2.0 * (A @ B.T))


def standardize_fit(X):
    X = np.asarray(X, dtype=np.float64)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return mean, std


def standardize_apply(X, mean, std):
    return (np.asarray(X, dtype=np.float64) - mean) / std


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def binary_log_loss(y_true, probs, eps=1e-12):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def rankdata(x):
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sv = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def roc_auc_exact(y_true, scores):
    """Exact tie-aware ROC-AUC via Mann-Whitney U rank equivalence."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r = rankdata(s)
    sum_pos_ranks = float(np.sum(r[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pr_auc_exact(y_true, scores):
    """Average Precision (step-wise area under Precision-Recall curve)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    # Keep last index of each distinct score threshold
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    tp = tps[distinct]
    fp = fps[distinct]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def train_test_split(X, y, test_size=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], X[te], y[tr], y[te]
