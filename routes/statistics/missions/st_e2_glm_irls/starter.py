import numpy as np
from stat_lab.math_utils import sigmoid


def irls_logistic(X, y, max_iter=25, tol=1e-8):
    """Fit logistic regression via Iteratively Reweighted Least Squares (IRLS).

    Args:
        X: (n, p) design matrix.
        y: (n,) binary outcomes in {0, 1}.
        max_iter: maximum Newton/IRLS iterations.
        tol: convergence tolerance on max |beta_new - beta|.

    Returns:
        beta: (p,) MLE coefficients.
        se: (p,) asymptotic standard errors from inverse Fisher information.
        deviance: float, -2 * log-likelihood at MLE.
    """
    # TODO 1: iterate eta = X @ beta, mu = sigmoid(eta), w = mu * (1 - mu), z = eta + (y - mu) / w
    raise NotImplementedError


def irls_poisson(X, y, max_iter=25, tol=1e-8):
    """Fit log-link Poisson GLM via Iteratively Reweighted Least Squares (IRLS).

    Args:
        X: (n, p) design matrix.
        y: (n,) non-negative count outcomes.
        max_iter: maximum Newton/IRLS iterations.
        tol: convergence tolerance on max |beta_new - beta|.

    Returns:
        beta: (p,) MLE coefficients.
        se: (p,) asymptotic standard errors from inverse Fisher information.
        deviance: float, 2 * sum(y * log(y / mu) - (y - mu)).
    """
    # TODO 2: iterate eta = X @ beta, mu = exp(eta), w = mu, z = eta + (y - mu) / mu
    raise NotImplementedError


def dispersion_estimate(y, mu, p):
    """Pearson chi-square dispersion estimate sum((y - mu)^2 / mu) / (n - p).

    Args:
        y: (n,) observed counts.
        mu: (n,) fitted Poisson means.
        p: number of fitted parameters (columns of X).

    Returns:
        float Pearson dispersion phi_hat (~1.0 for pure Poisson, >1 for overdispersion).
    """
    # TODO 3: compute Pearson chi-square statistic divided by residual degrees of freedom (n - p)
    raise NotImplementedError
