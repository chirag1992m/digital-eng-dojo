import numpy as np


def naive_ate(Y, A):
    """Unadjusted difference in means E[Y | A=1] - E[Y | A=0]."""
    # TODO 1: return mean of Y for treated (A == 1) minus control (A == 0)
    raise NotImplementedError


def ipw_hajek(Y, A, e, clip=0.02):
    """Stabilized (Hajek) Inverse Probability Weighted ATE with propensity clipping.

    Args:
        Y: (n,) outcomes.
        A: (n,) binary treatment indicator in {0, 1}.
        e: (n,) estimated propensity scores P(A = 1 | X).
        clip: clip propensity scores to [clip, 1 - clip] for stability.

    Returns:
        float Hajek IPW ATE estimate.
    """
    # TODO 2: clip e, form w1 = A / e_c and w0 = (1 - A) / (1 - e_c), normalize each arm by its weight sum
    raise NotImplementedError


def outcome_regression_ate(X, A, Y):
    """T-learner outcome regression: separate linear OLS models for A=1 and A=0.

    Args:
        X: (n, k) confounder matrix (intercept column added internally).
        A: (n,) binary treatment indicator in {0, 1}.
        Y: (n,) outcomes.

    Returns:
        ate: float, mean(mu1 - mu0) over all n units.
        mu1: (n,) predicted potential outcomes E[Y(1) | X] for all units.
        mu0: (n,) predicted potential outcomes E[Y(0) | X] for all units.
    """
    # TODO 3: fit OLS on treated rows (A==1) and control rows (A==0), predict mu1 and mu0 on all X
    raise NotImplementedError


def aipw_ate(Y, A, e, mu1, mu0, clip=0.02):
    """Robins-Rotnitzky-Zhao Doubly Robust Augmented IPW estimator and influence-function SE.

    Args:
        Y: (n,) outcomes.
        A: (n,) binary treatment indicator in {0, 1}.
        e: (n,) propensity score estimates.
        mu1: (n,) outcome model predictions E[Y | A=1, X].
        mu0: (n,) outcome model predictions E[Y | A=0, X].
        clip: propensity clipping threshold.

    Returns:
        ate: float, mean of the AIPW influence scores psi_i.
        se: float, std(psi, ddof=1) / sqrt(n).
    """
    # TODO 4: compute psi_i = (mu1 - mu0) + A*(Y - mu1)/e_c - (1 - A)*(Y - mu0)/(1 - e_c), return (mean, SE)
    raise NotImplementedError
