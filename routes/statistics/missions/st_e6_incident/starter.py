"""The feature analytics report came back alarming. Nothing crashed. There are three silent statistical bugs below."""
import numpy as np


def estimate_feature_ate(X, A, Y, collider):
    """Estimate the causal Average Treatment Effect of feature adoption A on outcome Y.

    Args:
        X: (n, k) pre-treatment user confounders.
        A: (n,) binary feature adoption indicator in {0, 1}.
        Y: (n,) post-launch outcome metric.
        collider: (n,) post-treatment engagement metric affected by BOTH A and Y.

    Returns:
        float estimated ATE of A on Y.
    """
    n = len(Y)
    Z = np.column_stack([np.ones(n, dtype=np.float64), A, X, collider])
    beta = np.linalg.lstsq(Z, Y, rcond=None)[0]
    return float(beta[1])


def median_survival_estimate(times, events):
    """Estimate median retention duration from right-censored survival data.

    Args:
        times: (n,) observed duration or censoring times.
        events: (n,) binary churn indicator (1 = churned, 0 = still active / right-censored).

    Returns:
        float estimated median survival time.
    """
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    return float(np.median(times[events == 1]))


def weighted_ipw(Y, A, e):
    """Estimate ATE via Inverse Probability Weighting from propensity scores e = P(A=1 | X).

    Args:
        Y: (n,) outcomes.
        A: (n,) binary treatment indicator in {0, 1}.
        e: (n,) estimated propensity scores (may include extreme values near 0 or 1).

    Returns:
        float IPW ATE estimate.
    """
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    return float(np.mean(A * Y / e) - np.mean((1.0 - A) * Y / (1.0 - e)))
