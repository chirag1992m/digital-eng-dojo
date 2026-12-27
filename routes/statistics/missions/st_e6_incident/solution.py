import numpy as np


def estimate_feature_ate(X, A, Y, collider):
    """Estimate the causal Average Treatment Effect of feature adoption A on outcome Y."""
    X = np.asarray(X, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = len(Y)
    # Control ONLY for pre-treatment confounders X; never condition on post-treatment collider.
    Z = np.column_stack([np.ones(n, dtype=np.float64), A, X])
    beta = np.linalg.lstsq(Z, Y, rcond=None)[0]
    return float(beta[1])


def median_survival_estimate(times, events):
    """Estimate median retention duration using the Kaplan-Meier survival curve."""
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    event_times = np.unique(times[events == 1])
    s_cur = 1.0
    for tk in event_times:
        n_k = float(np.sum(times >= tk))
        d_k = float(np.sum((times == tk) & (events == 1)))
        s_cur *= 1.0 - d_k / n_k
        if s_cur <= 0.5:
            return float(tk)
    return float(np.max(times))


def weighted_ipw(Y, A, e):
    """Stabilized Hajek IPW ATE with propensity clipping to [0.05, 0.95]."""
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    e_c = np.clip(np.asarray(e, dtype=np.float64), 0.05, 0.95)
    w1 = A / e_c
    w0 = (1.0 - A) / (1.0 - e_c)
    return float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))
