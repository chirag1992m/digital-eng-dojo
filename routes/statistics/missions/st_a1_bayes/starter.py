import math
import numpy as np
from stat_lab.math_utils import logsumexp, sigmoid


def posterior(prior, sensitivity, false_positive_rate):
    """Positive predictive value P(H | +) given prior, sensitivity P(+ | H), and FPR P(+ | ~H).
    Works on scalars (returning float) or NumPy arrays.
    """
    # TODO 1: compute true positives and false positives, then return tp / (tp + fp)
    raise NotImplementedError


def log_odds_update(prior, likelihood_ratios):
    """Sequential Bayesian update in log-odds space.
    prior: float in (0, 1).
    likelihood_ratios: iterable of positive Bayes factors L_k = P(E_k | H) / P(E_k | ~H).
    Returns the updated posterior probability as a float, without underflow on long sequences.
    """
    # TODO 2: convert prior to log-odds, add sum(log(likelihood_ratios)), apply sigmoid
    raise NotImplementedError


def bayes_grid(priors, likelihoods):
    """Normalized posterior distribution over a discrete grid of hypotheses.
    Uses log-space addition and logsumexp so tiny likelihoods (e.g. 1e-250) do not underflow.
    Returns a 1-D float64 NumPy array summing to 1.
    """
    # TODO 3: add log(priors) and log(likelihoods) safely (0 -> -inf), normalize with logsumexp
    raise NotImplementedError
