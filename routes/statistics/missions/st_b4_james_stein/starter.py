import numpy as np


def james_stein(y, sigma2):
    """Positive-part James-Stein estimator shrinking k >= 3 means toward 0.
    shrink = max(0, 1 - (k - 2) * sigma2 / ||y||^2). For k <= 2 returns y unchanged.
    """
    # TODO 1: implement positive-part James-Stein shrinkage toward 0
    raise NotImplementedError


def james_stein_grand_mean(y, sigma2):
    """Positive-part James-Stein estimator shrinking k >= 4 group means toward their grand mean y_bar.
    shrink = max(0, 1 - (k - 3) * sigma2 / sum((y - y_bar)^2)). For k <= 3 returns y unchanged.
    """
    # TODO 2: implement positive-part James-Stein shrinkage toward mean(y)
    raise NotImplementedError


def empirical_bayes_binomial(hits, trials):
    """Method-of-Moments Beta(alpha, beta) Empirical Bayes estimator for binomial counts.
    Subtracts binomial sampling variance from observed variance of p_hat = hits / trials to estimate
    the prior variance V_p of the Beta(alpha, beta) prior, then computes posterior_mean = (hits + alpha) / (trials + alpha + beta).
    Returns dict with keys: 'alpha', 'beta', 'posterior_mean'.
    """
    # TODO 3: estimate mu = sum(hits)/sum(trials), de-noised Beta prior variance, alpha, beta, and posterior_mean
    raise NotImplementedError
