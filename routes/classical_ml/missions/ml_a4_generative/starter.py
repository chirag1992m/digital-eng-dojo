import math
import numpy as np
from cml_lab.utils import logsumexp


class GaussianNB:
    """Gaussian Naive Bayes with diagonal per-class variances and log-space posterior normalization."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        """Estimate class priors, per-class feature means, and smoothed per-class feature variances."""
        # TODO 1: store classes_, log_priors_, means_, vars_ (with var_smoothing floor) and return self
        raise NotImplementedError

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using logsumexp."""
        # TODO 2: sum per-feature log Gaussian densities + log_priors_, subtract logsumexp
        raise NotImplementedError

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]


class LDA:
    """Linear Discriminant Analysis with shared pooled regularized covariance."""

    def __init__(self, reg=1e-4):
        self.reg = float(reg)

    def fit(self, X, y):
        """Estimate class priors, class means, shared pooled covariance + reg*I, and linear scores (W_, b_)."""
        # TODO 3: pool within-class scatter / max(n - K, 1) + reg*I, compute W_ = solve(cov, means.T).T
        # and b_ = -0.5 * sum(means * W_, axis=1) + log_priors_, return self
        raise NotImplementedError

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using linear scores and logsumexp."""
        # TODO 4: compute scores = X @ W_.T + b_ and subtract logsumexp(scores, axis=1, keepdims=True)
        raise NotImplementedError

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]


class QDA:
    """Quadratic Discriminant Analysis with per-class regularized covariance matrices."""

    def __init__(self, reg=1e-4):
        self.reg = float(reg)

    def fit(self, X, y):
        """Estimate class priors, class means, and per-class regularized covariances (and Cholesky/logdets)."""
        # TODO 5: for each class k, compute regularized cov_k = (Xc^T Xc)/max(n_k - 1, 1) + reg*I,
        # its Cholesky factor and log-determinant; return self
        raise NotImplementedError

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using quadratic scores and logsumexp."""
        # TODO 6: for each class k, compute log_prior - 0.5*logdet - 0.5*(x-mu)^T cov_k^-1 (x-mu),
        # then normalize across classes with logsumexp
        raise NotImplementedError

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]
