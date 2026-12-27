import numpy as np
from cml_lab.utils import sigmoid


def expected_calibration_error(y_true, probs, n_bins=10):
    """Expected Calibration Error across n_bins equal-width bins on [0, 1].

    Returns (ece, bin_acc, bin_conf) where:
      - ece: float, weighted sum of |acc(B_m) - conf(B_m)| by |B_m| / n.
      - bin_acc: float64 array of shape (n_bins,), empirical positive rate per bin (np.nan if empty).
      - bin_conf: float64 array of shape (n_bins,), mean predicted prob per bin (np.nan if empty).
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    bin_ids = np.minimum(n_bins - 1, np.floor(p * n_bins).astype(np.int64))
    bin_acc = np.full(n_bins, np.nan, dtype=np.float64)
    bin_conf = np.full(n_bins, np.nan, dtype=np.float64)
    ece = 0.0
    for m in range(n_bins):
        mask = bin_ids == m
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            bin_acc[m] = acc
            bin_conf[m] = conf
            ece += (cnt / n) * abs(acc - conf)
    return float(ece), bin_acc, bin_conf


def brier_decomposition(y_true, probs, n_bins=10):
    """Murphy (1973) decomposition of the Brier score into Reliability, Resolution, and Uncertainty.

    Verifies brier ~= reliability - resolution + uncertainty (exact when probs are constant within bins).
    Returns (brier, reliability, resolution, uncertainty) as floats.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    brier = float(np.mean((p - y) ** 2))
    o_bar = float(np.mean(y))
    uncertainty = float(o_bar * (1.0 - o_bar))
    bin_ids = np.minimum(n_bins - 1, np.floor(p * n_bins).astype(np.int64))
    reliability = 0.0
    resolution = 0.0
    for m in range(n_bins):
        mask = bin_ids == m
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            w = cnt / n
            reliability += w * (conf - acc) ** 2
            resolution += w * (acc - o_bar) ** 2
    return brier, float(reliability), float(resolution), uncertainty


def platt_scaling_fit(scores, y_true):
    """Fit 2-parameter Platt sigmoid P(y=1 | s) = sigmoid(a * s + b) via Newton-Raphson (IRLS).

    Returns (a, b) as floats.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    s_mean = float(np.mean(s))
    s_std = float(np.std(s))
    if s_std < 1e-12:
        s_std = 1.0
    z = (s - s_mean) / s_std
    X = np.column_stack([z, np.ones_like(z)])
    theta = np.zeros(2, dtype=np.float64)
    reg = 1e-6 * np.eye(2, dtype=np.float64)
    n = len(y)
    for _ in range(30):
        p = sigmoid(X @ theta)
        grad = (X.T @ (p - y)) / n + reg @ theta
        w = np.maximum(p * (1.0 - p), 1e-12)
        H = (X.T * w) @ X / n + reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-10:
            break
    a = float(theta[0] / s_std)
    b = float(theta[1] - theta[0] * s_mean / s_std)
    return a, b


def isotonic_pava(x, y):
    """Pool Adjacent Violators Algorithm (PAVA) for monotonically non-decreasing regression.

    Sorts inputs by x, collapses identical x values, and merges adjacent violating blocks
    in a single O(n) stack pass.
    Returns (x_sorted, y_iso) as 1-D float64 arrays of length len(x), ready for np.interp.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    order = np.argsort(xa, kind="mergesort")
    xs = xa[order]
    ys = ya[order]
    n = len(xs)
    if n == 0:
        return xs, ys

    # Group consecutive identical x values first so ties receive identical isotonic outputs
    stack = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        block_sum = float(np.sum(ys[i:j]))
        block_cnt = j - i
        stack.append([block_sum, block_cnt])
        while len(stack) >= 2 and (stack[-2][0] / stack[-2][1]) > (stack[-1][0] / stack[-1][1]):
            s2, c2 = stack.pop()
            stack[-1][0] += s2
            stack[-1][1] += c2
        i = j

    y_iso = np.empty(n, dtype=np.float64)
    pos = 0
    for s_val, cnt in stack:
        y_iso[pos : pos + cnt] = s_val / cnt
        pos += cnt
    return xs, y_iso
