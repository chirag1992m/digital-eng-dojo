import math
import numpy as np
from stat_lab.math_utils import rankdata


def pearson_r(x, y):
    """Sample Pearson linear correlation coefficient between 1-D arrays x and y.
    Returns 0.0 if either array has zero variance.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    dx = xa - np.mean(xa)
    dy = ya - np.mean(ya)
    denom = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))
    return 0.0 if denom == 0.0 else float(np.sum(dx * dy) / denom)


def spearman_rho(x, y):
    """Spearman rank correlation using average ranks (stat_lab.math_utils.rankdata)."""
    return pearson_r(rankdata(x), rankdata(y))


def kendall_tau(x, y):
    """Kendall's tau-b rank correlation, handling ties via
    (C - D) / sqrt((C + D + Tx) * (C + D + Ty)).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    c = d = tx = ty = 0
    for i in range(n - 1):
        dx = xa[i + 1 :] - xa[i]
        dy = ya[i + 1 :] - ya[i]
        prod = dx * dy
        c += int(np.sum(prod > 0.0))
        d += int(np.sum(prod < 0.0))
        tx += int(np.sum((dx == 0.0) & (dy != 0.0)))
        ty += int(np.sum((dy == 0.0) & (dx != 0.0)))
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    return 0.0 if denom == 0.0 else float((c - d) / denom)


def upper_tail_dependence(x, y, q=0.95):
    """Empirical upper tail dependence P(F_Y(Y) > q | F_X(X) > q),
    where F_X(X) = rankdata(x) / (n + 1) and F_Y(Y) = rankdata(y) / (n + 1).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    u = rankdata(xa) / (n + 1.0)
    v = rankdata(ya) / (n + 1.0)
    mask = u > q
    if not np.any(mask):
        return 0.0
    return float(np.mean(v[mask] > q))
