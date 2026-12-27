import math
import numpy as np
from stat_lab.math_utils import chi2_sf, norm_sf


def run_sequential_decision(daily_ctrl, daily_trt, alpha=0.05, tau2=0.04):
    """Monitor an experiment daily using always-valid mSPRT p-values.

    Returns (shipped: bool, stop_day: int | None, p_trace: list[float]).
    """
    ctrl_all, trt_all = [], []
    p_trace = []
    shipped = False
    stop_day = None
    best_log_lam = 0.0

    for day, (dc, dt) in enumerate(zip(daily_ctrl, daily_trt), start=1):
        ctrl_all.append(np.asarray(dc, dtype=np.float64))
        trt_all.append(np.asarray(dt, dtype=np.float64))
        c = np.concatenate(ctrl_all)
        t = np.concatenate(trt_all)
        diff = float(np.mean(t) - np.mean(c))
        se2 = float(np.var(c, ddof=1) / len(c) + np.var(t, ddof=1) / len(t))
        se2 = max(se2, 1e-12)
        log_lam = 0.5 * math.log(se2 / (se2 + tau2)) + (tau2 * diff * diff) / (2.0 * se2 * (se2 + tau2))
        if log_lam > best_log_lam:
            best_log_lam = log_lam
        p_val = float(math.exp(-best_log_lam))
        p_trace.append(p_val)
        if not shipped and p_val <= alpha:
            shipped = True
            stop_day = day

    return shipped, stop_day, p_trace


def compute_cuped_lift(y_ctrl, x_ctrl, y_trt, x_trt):
    """Estimate unbiased CUPED-adjusted treatment lift using pooled theta and pooled mean(X)."""
    y_ctrl = np.asarray(y_ctrl, dtype=np.float64)
    x_ctrl = np.asarray(x_ctrl, dtype=np.float64)
    y_trt = np.asarray(y_trt, dtype=np.float64)
    x_trt = np.asarray(x_trt, dtype=np.float64)

    y_all = np.concatenate([y_ctrl, y_trt])
    x_all = np.concatenate([x_ctrl, x_trt])
    x_mean = float(np.mean(x_all))
    xc = x_all - x_mean
    denom = float(np.sum(xc * xc))
    theta = float(np.sum((y_all - float(np.mean(y_all))) * xc) / denom) if denom > 0.0 else 0.0

    yc_adj = y_ctrl - theta * (x_ctrl - x_mean)
    yt_adj = y_trt - theta * (x_trt - x_mean)

    lift = float(np.mean(yt_adj) - np.mean(yc_adj))
    se_cuped = float(math.sqrt(np.var(yc_adj, ddof=1) / len(yc_adj) + np.var(yt_adj, ddof=1) / len(yt_adj)))
    return lift, se_cuped


def validate_experiment_health(n_ctrl, n_trt, alpha=0.001):
    """Check a 50/50 split for Sample Ratio Mismatch with Pearson's chi-square test."""
    total = float(n_ctrl + n_trt)
    if total <= 0:
        return True, 1.0
    exp = 0.5 * total
    stat = ((float(n_ctrl) - exp) ** 2 + (float(n_trt) - exp) ** 2) / exp
    p_value = float(chi2_sf(stat, 1))
    is_healthy = p_value >= alpha
    return bool(is_healthy), p_value
