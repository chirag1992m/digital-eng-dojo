import math
import numpy as np
from stat_lab.math_utils import t_two_sided_p


def _welch_diff(trt, ctrl):
    nt, nc = len(trt), len(ctrl)
    diff = float(np.mean(trt) - np.mean(ctrl))
    vt = float(np.var(trt, ddof=1)) / nt
    vc = float(np.var(ctrl, ddof=1)) / nc
    se2 = vt + vc
    if se2 <= 0.0:
        return diff, 0.0, 1.0 if diff == 0.0 else 0.0
    se = math.sqrt(se2)
    df = (se2 ** 2) / ((vt ** 2) / (nt - 1) + (vc ** 2) / (nc - 1))
    p = float(t_two_sided_p(diff / se, df))
    return diff, se, p


def cuped_theta(y, x):
    """Compute the optimal pooled CUPED coefficient theta = Cov(Y, X) / Var(X)."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    xc = x - float(np.mean(x))
    denom = float(np.sum(xc * xc))
    if denom <= 0.0:
        return 0.0
    yc = y - float(np.mean(y))
    return float(np.sum(yc * xc) / denom)


def cuped_adjust(y, x, theta=None):
    """Return CUPED-adjusted outcomes: y - theta * (x - mean(x))."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if theta is None:
        theta = cuped_theta(y, x)
    return y - float(theta) * (x - float(np.mean(x)))


def cuped_ab_test(y_ctrl, x_ctrl, y_trt, x_trt):
    """Run a two-arm CUPED A/B test using a single pooled theta and pooled mean(X)."""
    y_ctrl = np.asarray(y_ctrl, dtype=np.float64)
    x_ctrl = np.asarray(x_ctrl, dtype=np.float64)
    y_trt = np.asarray(y_trt, dtype=np.float64)
    x_trt = np.asarray(x_trt, dtype=np.float64)

    y_all = np.concatenate([y_ctrl, y_trt])
    x_all = np.concatenate([x_ctrl, x_trt])
    theta = cuped_theta(y_all, x_all)
    y_all_adj = cuped_adjust(y_all, x_all, theta=theta)

    nc = len(y_ctrl)
    yc_adj = y_all_adj[:nc]
    yt_adj = y_all_adj[nc:]

    _, se_raw, p_raw = _welch_diff(y_trt, y_ctrl)
    lift, se_cuped, p_cuped = _welch_diff(yt_adj, yc_adj)
    var_red = float(1.0 - (se_cuped ** 2) / (se_raw ** 2)) if se_raw > 0.0 else 0.0
    return float(lift), float(se_raw), float(se_cuped), var_red, float(p_raw), float(p_cuped)
