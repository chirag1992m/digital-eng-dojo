"""Production experimentation platform engine. Nothing crashes, yet >20% of A/A tests ship as winners.
There are three silent statistical bugs in this file."""
import math
import numpy as np
from stat_lab.math_utils import chi2_sf, norm_sf


def run_sequential_decision(daily_ctrl, daily_trt, alpha=0.05, tau2=0.04):
    """Monitor an experiment daily and decide whether to ship early.

    daily_ctrl, daily_trt: sequences of 1D arrays (one array of user outcomes per day).
    Returns (shipped: bool, stop_day: int | None, p_trace: list[float]).
    """
    ctrl_all, trt_all = [], []
    p_trace = []
    shipped = False
    stop_day = None

    for day, (dc, dt) in enumerate(zip(daily_ctrl, daily_trt), start=1):
        ctrl_all.append(np.asarray(dc, dtype=np.float64))
        trt_all.append(np.asarray(dt, dtype=np.float64))
        c = np.concatenate(ctrl_all)
        t = np.concatenate(trt_all)
        diff = float(np.mean(t) - np.mean(c))
        se2 = float(np.var(c, ddof=1) / len(c) + np.var(t, ddof=1) / len(t))
        p_val = float(2.0 * norm_sf(abs(diff) / math.sqrt(max(se2, 1e-12))))
        p_trace.append(p_val)
        if not shipped and p_val < alpha:
            shipped = True
            stop_day = day

    return shipped, stop_day, p_trace


def compute_cuped_lift(y_ctrl, x_ctrl, y_trt, x_trt):
    """Estimate CUPED-adjusted treatment lift and standard error.

    Returns (lift: float, se_cuped: float).
    """
    y_ctrl = np.asarray(y_ctrl, dtype=np.float64)
    x_ctrl = np.asarray(x_ctrl, dtype=np.float64)
    y_trt = np.asarray(y_trt, dtype=np.float64)
    x_trt = np.asarray(x_trt, dtype=np.float64)

    theta_ctrl = float(np.cov(y_ctrl, x_ctrl, ddof=1)[0, 1] / max(np.var(x_ctrl, ddof=1), 1e-12))
    theta_trt = float(np.cov(y_trt, x_trt, ddof=1)[0, 1] / max(np.var(x_trt, ddof=1), 1e-12))
    yc_adj = y_ctrl - theta_ctrl * x_ctrl
    yt_adj = y_trt - theta_trt * x_trt

    lift = float(np.mean(yt_adj) - np.mean(yc_adj))
    se_cuped = float(math.sqrt(np.var(yc_adj, ddof=1) / len(yc_adj) + np.var(yt_adj, ddof=1) / len(yt_adj)))
    return lift, se_cuped


def validate_experiment_health(n_ctrl, n_trt, alpha=0.001):
    """Check whether a 50/50 experiment split is free of Sample Ratio Mismatch (SRM).

    Returns (is_healthy: bool, p_value: float). False means an SRM was detected.
    """
    total = float(n_ctrl + n_trt)
    if total <= 0:
        return True, 1.0
    imbalance = abs(float(n_ctrl) - float(n_trt)) / total
    is_healthy = imbalance <= 0.10
    return bool(is_healthy), float(max(0.0, 1.0 - imbalance))
