import numpy as np
from stat_lab.math_utils import chi2_sf


def kaplan_meier(times, events):
    """Exact Kaplan-Meier product-limit survival curve and Greenwood standard errors."""
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    event_times = np.unique(times[events == 1])
    m = len(event_times)
    if m == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    surv = np.empty(m, dtype=np.float64)
    se = np.empty(m, dtype=np.float64)
    s_cur = 1.0
    gw_sum = 0.0
    for k, tk in enumerate(event_times):
        n_k = float(np.sum(times >= tk))
        d_k = float(np.sum((times == tk) & (events == 1)))
        s_cur *= 1.0 - d_k / n_k
        surv[k] = s_cur
        if n_k > d_k:
            gw_sum += d_k / (n_k * (n_k - d_k))
            se[k] = s_cur * np.sqrt(gw_sum)
        else:
            se[k] = 0.0
    return event_times, surv, se


def log_rank_test(times, events, group):
    """Mantel-Cox two-sample log-rank test comparing group == 1 vs group == 0."""
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    group = np.asarray(group, dtype=np.int64)
    event_times = np.unique(times[events == 1])

    o1_tot, e1_tot, v_tot = 0.0, 0.0, 0.0
    for tk in event_times:
        at_risk = times >= tk
        ev = (times == tk) & (events == 1)
        n_k = float(np.sum(at_risk))
        n1_k = float(np.sum(at_risk & (group == 1)))
        d_k = float(np.sum(ev))
        d1_k = float(np.sum(ev & (group == 1)))
        o1_tot += d1_k
        e1_tot += d_k * (n1_k / n_k)
        if n_k > 1.0:
            v_tot += (n1_k * (n_k - n1_k) * d_k * (n_k - d_k)) / (n_k * n_k * (n_k - 1.0))

    chi2 = float(((o1_tot - e1_tot) ** 2) / max(v_tot, 1e-12))
    p_val = float(chi2_sf(chi2, 1))
    return chi2, p_val


def cox_ph_fit(times, events, X, max_iter=30, tol=1e-7):
    """Cox Proportional Hazards MLE via Newton-Raphson on Breslow's partial log-likelihood."""
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    event_times = np.unique(times[events == 1])

    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta)
        grad = np.zeros(p, dtype=np.float64)
        info = np.zeros((p, p), dtype=np.float64)

        for tk in event_times:
            ev_mask = (times == tk) & (events == 1)
            risk_mask = times >= tk
            d_k = float(np.sum(ev_mask))
            w = exp_eta[risk_mask]
            X_r = X[risk_mask]
            s0 = float(np.sum(w))
            pw = w / s0
            x_bar = pw @ X_r
            grad += np.sum(X[ev_mask], axis=0) - d_k * x_bar
            diff = X_r - x_bar
            info += d_k * ((diff * pw[:, None]).T @ diff)

        step = np.linalg.solve(info + 1e-10 * np.eye(p), grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break

    return beta, np.exp(beta)
