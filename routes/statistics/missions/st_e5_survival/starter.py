import numpy as np
from stat_lab.math_utils import chi2_sf


def kaplan_meier(times, events):
    """Exact Kaplan-Meier product-limit survival curve and Greenwood standard errors.

    Args:
        times: (n,) observed duration or censoring times (> 0).
        events: (n,) binary event indicator (1 = event observed, 0 = right-censored).

    Returns:
        event_times: (m,) sorted unique times where at least one event occurred.
        surv: (m,) Kaplan-Meier survival probability S(t_k) at each event time.
        se: (m,) Greenwood standard error of S(t_k) at each event time.
    """
    # TODO 1: step through unique event times, updating S(t_k) *= (1 - d_k / n_k) and Greenwood SE
    raise NotImplementedError


def log_rank_test(times, events, group):
    """Mantel-Cox two-sample log-rank test comparing group == 1 vs group == 0.

    Args:
        times: (n,) observed times.
        events: (n,) binary event indicator (1 = event, 0 = censored).
        group: (n,) binary arm indicator in {0, 1}.

    Returns:
        chi2: float Mantel-Cox chi-square test statistic (1 df).
        p_val: float two-sided p-value computed via chi2_sf(chi2, 1).
    """
    # TODO 2: accumulate observed O1, expected E1, and hypergeometric variance V across unique event times
    raise NotImplementedError


def cox_ph_fit(times, events, X, max_iter=30, tol=1e-7):
    """Cox Proportional Hazards MLE via Newton-Raphson on Breslow's partial log-likelihood.

    Args:
        times: (n,) observed times.
        events: (n,) binary event indicator (1 = event, 0 = censored).
        X: (n, p) covariate matrix (no intercept column—baseline hazard absorbs any constant).
        max_iter: maximum Newton-Raphson iterations.
        tol: convergence tolerance on max |step|.

    Returns:
        beta: (p,) estimated log-hazard ratios.
        hazard_ratios: (p,) exp(beta).
    """
    # TODO 3: maximize Breslow partial log-likelihood with Newton-Raphson steps using score & Fisher information
    raise NotImplementedError
