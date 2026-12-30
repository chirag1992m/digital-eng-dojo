import math
import numpy as np
from cml_lab.utils import pairwise_sq_dists, sigmoid


def weighted_logistic_fit(X, y, pos_weight=1.0, l2=1e-2, lr=0.2, steps=400):
    """Binary logistic regression with positive-class loss/gradient scaled by pos_weight.

    Minimizes (1 / sum(sw)) * sum(sw_i * BCE(y_i, sigmoid(x_i @ w + b))) + 0.5 * l2 * ||w||^2
    where sw_i = pos_weight if y_i == 1 else 1.0.

    Returns (w, b) where w is a 1-D float64 array of shape (d,) and b is a float.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _, d = X.shape
    sw = np.where(y == 1.0, float(pos_weight), 1.0)
    w_sum = float(np.sum(sw))
    pi_eff = float(np.clip(np.sum(sw * y) / max(w_sum, 1e-12), 1e-6, 1.0 - 1e-6))

    w = np.zeros(d, dtype=np.float64)
    b = math.log(pi_eff / (1.0 - pi_eff))
    for _ in range(int(steps)):
        p = sigmoid(X @ w + b)
        err = sw * (p - y)
        grad_w = (X.T @ err) / w_sum + float(l2) * w
        grad_b = float(np.sum(err)) / w_sum
        w -= float(lr) * grad_w
        b -= float(lr) * grad_b
    return w, float(b)


def smote_oversample(X, y, k=5, target_ratio=0.5, seed=0):
    """SMOTE: synthesize minority (y == 1) points by interpolating toward k nearest minority neighbors.

    target_ratio: desired fraction of minority samples in the returned dataset, e.g. 0.5 for 50/50.
    Returns (X_res, y_res) with all original samples plus synthetic minority samples.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    X_min = X[y == 1]
    n_pos = len(X_min)
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or not (0.0 < target_ratio < 1.0):
        return X.copy(), y.copy()

    n_target = int(round(n_neg * float(target_ratio) / (1.0 - float(target_ratio))))
    n_synth = n_target - n_pos
    if n_synth <= 0:
        return X.copy(), y.copy()

    d2 = pairwise_sq_dists(X_min)
    np.fill_diagonal(d2, np.inf)
    k_eff = min(int(k), n_pos - 1)
    nbrs = np.argsort(d2, axis=1)[:, :k_eff]

    rng = np.random.default_rng(seed)
    base = rng.integers(0, n_pos, size=n_synth)
    pick = rng.integers(0, k_eff, size=n_synth)
    other = nbrs[base, pick]
    alpha = rng.uniform(0.0, 1.0, size=(n_synth, 1))
    X_synth = X_min[base] + alpha * (X_min[other] - X_min[base])

    X_res = np.vstack([X, X_synth])
    y_res = np.concatenate([y, np.ones(n_synth, dtype=np.int64)])
    return X_res, y_res


def recalibrate_prior_shift(probs, pi_train, pi_true):
    """Exact Bayes log-odds prior-shift correction after oversampling or class weighting.

    logit(p_cal) = logit(p) - logit(pi_train) + logit(pi_true), then sigmoid(logit(p_cal)).
    Works on scalars (returning float) or NumPy arrays.
    """
    raw = np.asarray(probs, dtype=np.float64)
    p = np.clip(raw, 1e-12, 1.0 - 1e-12)
    logit_p = np.log(p / (1.0 - p))
    logit_tr = math.log(float(pi_train) / (1.0 - float(pi_train)))
    logit_true = math.log(float(pi_true) / (1.0 - float(pi_true)))
    out = sigmoid(logit_p - logit_tr + logit_true)
    return float(out) if raw.ndim == 0 else out
