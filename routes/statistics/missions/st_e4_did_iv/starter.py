import numpy as np
from stat_lab.math_utils import t_two_sided_p


def did_estimate(y_treat_pre, y_treat_post, y_ctrl_pre, y_ctrl_post):
    """Exact 2x2 Difference-in-Differences estimator and standard error.

    Args:
        y_treat_pre, y_treat_post, y_ctrl_pre, y_ctrl_post: 1D outcome arrays for the four cells.

    Returns:
        est: float, (mean(treat_post) - mean(treat_pre)) - (mean(ctrl_post) - mean(ctrl_pre)).
        se: float, independent-cell standard error sqrt(sum(var_c / n_c)) with ddof=1.
    """
    # TODO 1: compute the 2x2 difference-in-differences estimate and its standard error
    raise NotImplementedError


def parallel_trends_check(y_treat_series, y_ctrl_series, pre_len):
    """Test for a pre-treatment differential linear trend between treated and control series.

    Args:
        y_treat_series: 1D array of treated group means over time (length >= pre_len).
        y_ctrl_series: 1D array of control group means over time (length >= pre_len).
        pre_len: number of pre-treatment periods (must be >= 3).

    Returns:
        slope: float, OLS slope of (y_treat - y_ctrl)[:pre_len] on time index 0..pre_len-1.
        p_val: float, two-sided t-test p-value for H0: slope == 0 (df = pre_len - 2).
    """
    # TODO 2: regress diff[:pre_len] on [1, t] and compute two-sided p-value with t_two_sided_p
    raise NotImplementedError


def iv_2sls(y, d, z, X=None):
    """Two-Stage Least Squares (2SLS) instrumental variables estimator.

    Args:
        y: (n,) outcome vector.
        d: (n,) endogenous treatment variable.
        z: (n,) or (n, q) excluded instrument(s).
        X: optional (n, k) exogenous control matrix (intercept added automatically).

    Returns:
        beta_iv: float, 2SLS causal effect estimate on d.
        se_iv: float, homoskedastic 2SLS standard error using actual d for residuals.
        first_stage_f: float, partial F-statistic for excluded instrument(s) z in stage 1.
    """
    # TODO 3: run stage-1 regression d ~ [1, X, z] for d_hat and partial F, then stage-2 y ~ [1, X, d_hat]
    raise NotImplementedError
