import numpy as np
from stat_lab.math_utils import t_two_sided_p


def did_estimate(y_treat_pre, y_treat_post, y_ctrl_pre, y_ctrl_post):
    """Exact 2x2 Difference-in-Differences estimator and standard error."""
    tp0 = np.asarray(y_treat_pre, dtype=np.float64)
    tp1 = np.asarray(y_treat_post, dtype=np.float64)
    cp0 = np.asarray(y_ctrl_pre, dtype=np.float64)
    cp1 = np.asarray(y_ctrl_post, dtype=np.float64)
    est = float((np.mean(tp1) - np.mean(tp0)) - (np.mean(cp1) - np.mean(cp0)))
    var = sum(np.var(a, ddof=1) / len(a) for a in (tp0, tp1, cp0, cp1))
    return est, float(np.sqrt(var))


def parallel_trends_check(y_treat_series, y_ctrl_series, pre_len):
    """Test for a pre-treatment differential linear trend between treated and control series."""
    yt = np.asarray(y_treat_series, dtype=np.float64)[:pre_len]
    yc = np.asarray(y_ctrl_series, dtype=np.float64)[:pre_len]
    diff = yt - yc
    t = np.arange(pre_len, dtype=np.float64)
    tc = t - np.mean(t)
    ss_t = float(np.sum(tc ** 2))
    slope = float(np.sum(tc * (diff - np.mean(diff))) / ss_t)
    resid = diff - (np.mean(diff) + slope * tc)
    df = pre_len - 2
    s2 = float(np.sum(resid ** 2) / df)
    se_slope = float(np.sqrt(max(s2, 1e-18) / ss_t))
    t_stat = slope / max(se_slope, 1e-12)
    p_val = float(t_two_sided_p(t_stat, df))
    return slope, p_val


def iv_2sls(y, d, z, X=None):
    """Two-Stage Least Squares (2SLS) instrumental variables estimator."""
    y = np.asarray(y, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    z_mat = np.asarray(z, dtype=np.float64)
    if z_mat.ndim == 1:
        z_mat = z_mat[:, None]
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    if X is not None:
        X_mat = np.asarray(X, dtype=np.float64)
        if X_mat.ndim == 1:
            X_mat = X_mat[:, None]
        W_null = np.hstack([ones, X_mat])
    else:
        W_null = ones

    W_first = np.hstack([W_null, z_mat])
    gamma = np.linalg.lstsq(W_first, d, rcond=None)[0]
    d_hat = W_first @ gamma
    gamma_null = np.linalg.lstsq(W_null, d, rcond=None)[0]
    d_null = W_null @ gamma_null

    rss0 = float(np.sum((d - d_null) ** 2))
    rss1 = float(np.sum((d - d_hat) ** 2))
    q = z_mat.shape[1]
    df2 = n - W_first.shape[1]
    first_stage_f = float(((rss0 - rss1) / q) / max(rss1 / df2, 1e-15))

    W_stage2 = np.hstack([W_null, d_hat[:, None]])
    W_actual = np.hstack([W_null, d[:, None]])
    theta = np.linalg.lstsq(W_stage2, y, rcond=None)[0]
    beta_iv = float(theta[-1])

    resid = y - W_actual @ theta
    sigma2 = float(np.sum(resid ** 2) / (n - W_stage2.shape[1]))
    cov = sigma2 * np.linalg.inv(W_stage2.T @ W_stage2)
    se_iv = float(np.sqrt(cov[-1, -1]))
    return beta_iv, se_iv, first_stage_f
