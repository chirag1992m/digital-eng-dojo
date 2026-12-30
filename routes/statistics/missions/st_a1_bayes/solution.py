import math
import numpy as np
from stat_lab.math_utils import logsumexp, sigmoid


def posterior(prior, sensitivity, false_positive_rate):
    """Positive predictive value P(H | +) given prior, sensitivity P(+ | H), and FPR P(+ | ~H).
    Works on scalars (returning float) or NumPy arrays.
    """
    p = np.asarray(prior, dtype=np.float64)
    sens = np.asarray(sensitivity, dtype=np.float64)
    fpr = np.asarray(false_positive_rate, dtype=np.float64)
    tp = p * sens
    fp = (1.0 - p) * fpr
    out = tp / (tp + fp)
    return float(out) if out.ndim == 0 else out


def log_odds_update(prior, likelihood_ratios):
    """Sequential Bayesian update in log-odds space.
    prior: float in (0, 1).
    likelihood_ratios: iterable of positive Bayes factors L_k = P(E_k | H) / P(E_k | ~H).
    Returns the updated posterior probability as a float, without underflow on long sequences.
    """
    log_odds = math.log(prior / (1.0 - prior))
    lrs = np.asarray(likelihood_ratios, dtype=np.float64)
    if lrs.size > 0:
        log_odds += float(np.sum(np.log(lrs)))
    return float(sigmoid(log_odds))


def bayes_grid(priors, likelihoods):
    """Normalized posterior distribution over a discrete grid of hypotheses.
    Uses log-space addition and logsumexp so tiny likelihoods (e.g. 1e-250) do not underflow.
    Returns a 1-D float64 NumPy array summing to 1.
    """
    p = np.asarray(priors, dtype=np.float64)
    lik = np.asarray(likelihoods, dtype=np.float64)
    valid = (p > 0.0) & (lik > 0.0)
    log_joint = np.full(p.shape, -np.inf, dtype=np.float64)
    log_joint[valid] = np.log(p[valid]) + np.log(lik[valid])
    log_post = log_joint - logsumexp(log_joint)
    return np.exp(log_post)
