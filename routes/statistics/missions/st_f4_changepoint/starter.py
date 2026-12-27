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
    # TODO 1: implement two-sided CUSUM tracking S_pos, S_neg, and alarm indices.
    raise NotImplementedError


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
    # TODO 2: implement Student-t predictive log-PDF, log-space run-length update, and conjugate NIG update.
    raise NotImplementedError
