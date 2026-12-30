"""Online changepoint detection: two-sided Page's CUSUM and Adams & MacKay (2007) BOCPD."""
import math
import numpy as np
from stat_lab.math_utils import log_gamma, logsumexp


def cusum_detect(x, mu0, k, h):
    """Two-sided Page's CUSUM without reset.

    Updates:
        S_pos[t] = max(0.0, S_pos[t-1] + (x[t] - mu0) - k)
        S_neg[t] = max(0.0, S_neg[t-1] + (mu0 - x[t]) - k)
    Returns (alarms, S_pos, S_neg) where alarms is a list of indices t with S_pos[t] > h or S_neg[t] > h.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    S_pos = np.zeros(n, dtype=np.float64)
    S_neg = np.zeros(n, dtype=np.float64)
    alarms = []
    s_pos = 0.0
    s_neg = 0.0
    for t in range(n):
        diff = float(x[t]) - mu0
        s_pos = max(0.0, s_pos + diff - k)
        s_neg = max(0.0, s_neg - diff - k)
        S_pos[t] = s_pos
        S_neg[t] = s_neg
        if s_pos > h or s_neg > h:
            alarms.append(t)
    return alarms, S_pos, S_neg


def _nig_student_t_logpdf(xt, mu, kappa, alpha, beta):
    """Log predictive density of xt under Normal-Inverse-Gamma(mu, kappa, alpha, beta)."""
    df = 2.0 * alpha
    scale2 = beta * (kappa + 1.0) / (alpha * kappa)
    denom = df * scale2
    return (
        log_gamma(alpha + 0.5)
        - log_gamma(alpha)
        - 0.5 * np.log(math.pi * denom)
        - (alpha + 0.5) * np.log1p(((xt - mu) ** 2) / denom)
    )


def bocpd(x, hazard, mu0, kappa0, alpha0, beta0):
    """Exact Bayesian Online Changepoint Detection with Normal-Inverse-Gamma conjugate prior.

    Convention: run length r_t in {0, ..., t} is the number of *prior* observations in the current
    segment before x[t] (so r_t = 0 means x[t] starts a brand-new regime drawn from the prior).
    At t = 0: R_mat[0, 0] = 1.0, expected_rl[0] = 0.0, cp_prob[0] = 1.0.
    At t >= 1:
        r_t = 0     has unnormalized log-weight log(hazard) + log p(x[t] | prior)
        r_t = r + 1 has unnormalized log-weight log(1 - hazard) + log R[r] + log p(x[t] | stats_r)
    Returns (R_mat, expected_rl, cp_prob):
        R_mat:       (T, T) posterior run-length probabilities R_mat[t, r] = P(r_t = r | x_{0:t})
        expected_rl: (T,)   posterior expected run length E[r_t | x_{0:t}]
        cp_prob:     (T,)   posterior changepoint probability P(r_t = 0 | x_{0:t})
    """
    x = np.asarray(x, dtype=np.float64)
    T = len(x)
    R_mat = np.zeros((T, T), dtype=np.float64)
    expected_rl = np.zeros(T, dtype=np.float64)
    cp_prob = np.zeros(T, dtype=np.float64)
    if T == 0:
        return R_mat, expected_rl, cp_prob

    log_h = math.log(float(hazard))
    log_1mh = math.log(1.0 - float(hazard))

    # Step t = 0: first datum initializes run length r_0 = 0
    R = np.array([1.0], dtype=np.float64)
    R_mat[0, 0] = 1.0
    expected_rl[0] = 0.0
    cp_prob[0] = 1.0

    x0 = float(x[0])
    kappa = np.array([kappa0 + 1.0], dtype=np.float64)
    mu = np.array([(kappa0 * mu0 + x0) / (kappa0 + 1.0)], dtype=np.float64)
    alpha = np.array([alpha0 + 0.5], dtype=np.float64)
    beta = np.array([beta0 + 0.5 * kappa0 * ((x0 - mu0) ** 2) / (kappa0 + 1.0)], dtype=np.float64)

    for t in range(1, T):
        xt = float(x[t])
        log_p_new = float(_nig_student_t_logpdf(xt, mu0, kappa0, alpha0, beta0))
        log_p_grow = _nig_student_t_logpdf(xt, mu, kappa, alpha, beta)

        log_cp = log_h + log_p_new
        log_grow = log_1mh + np.log(np.maximum(R, 1e-300)) + log_p_grow
        log_post = np.empty(t + 1, dtype=np.float64)
        log_post[0] = log_cp
        log_post[1:] = log_grow
        log_post -= logsumexp(log_post)
        R = np.exp(log_post)

        R_mat[t, : t + 1] = R
        expected_rl[t] = float(np.dot(np.arange(t + 1, dtype=np.float64), R))
        cp_prob[t] = float(R[0])

        # Conjugate NIG update for all t + 1 candidate run lengths
        mu_prev = np.concatenate(([mu0], mu))
        kappa_prev = np.concatenate(([kappa0], kappa))
        alpha_prev = np.concatenate(([alpha0], alpha))
        beta_prev = np.concatenate(([beta0], beta))

        kappa = kappa_prev + 1.0
        mu = (kappa_prev * mu_prev + xt) / kappa
        alpha = alpha_prev + 0.5
        beta = beta_prev + 0.5 * kappa_prev * ((xt - mu_prev) ** 2) / kappa

    return R_mat, expected_rl, cp_prob
