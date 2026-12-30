import math
import numpy as np
from cml_lab.utils import logsumexp


class GaussianNB:
    """Gaussian Naive Bayes with diagonal per-class variances and log-space posterior normalization."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        """Estimate class priors, per-class feature means, and smoothed per-class feature variances."""
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y)
        n, d = Xa.shape
        self.classes_ = np.unique(ya)
        k_cnt = len(self.classes_)
        self.log_priors_ = np.empty(k_cnt, dtype=np.float64)
        self.means_ = np.empty((k_cnt, d), dtype=np.float64)
        self.vars_ = np.empty((k_cnt, d), dtype=np.float64)
        for i, c in enumerate(self.classes_):
            Xk = Xa[ya == c]
            self.log_priors_[i] = math.log(len(Xk) / n)
            self.means_[i] = np.mean(Xk, axis=0)
            self.vars_[i] = np.var(Xk, axis=0) + self.var_smoothing
        return self

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using logsumexp."""
        Xa = np.asarray(X, dtype=np.float64)
        n = Xa.shape[0]
        k_cnt = len(self.classes_)
        log_joint = np.empty((n, k_cnt), dtype=np.float64)
        log_2pi = math.log(2.0 * math.pi)
        for i in range(k_cnt):
            diff = Xa - self.means_[i]
            var = self.vars_[i]
            log_lik = -0.5 * np.sum(log_2pi + np.log(var) + (diff * diff) / var, axis=1)
            log_joint[:, i] = self.log_priors_[i] + log_lik
        return log_joint - logsumexp(log_joint, axis=1, keepdims=True)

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
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y)
        n, d = Xa.shape
        self.classes_ = np.unique(ya)
        k_cnt = len(self.classes_)
        self.log_priors_ = np.empty(k_cnt, dtype=np.float64)
        self.means_ = np.empty((k_cnt, d), dtype=np.float64)
        scatter = np.zeros((d, d), dtype=np.float64)
        for i, c in enumerate(self.classes_):
            Xk = Xa[ya == c]
            self.log_priors_[i] = math.log(len(Xk) / n)
            mu = np.mean(Xk, axis=0)
            self.means_[i] = mu
            Xc = Xk - mu
            scatter += Xc.T @ Xc
        self.cov_ = scatter / max(n - k_cnt, 1) + self.reg * np.eye(d, dtype=np.float64)
        self.W_ = np.linalg.solve(self.cov_, self.means_.T).T
        self.b_ = -0.5 * np.sum(self.means_ * self.W_, axis=1) + self.log_priors_
        return self

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using linear scores and logsumexp."""
        Xa = np.asarray(X, dtype=np.float64)
        scores = Xa @ self.W_.T + self.b_
        return scores - logsumexp(scores, axis=1, keepdims=True)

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
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y)
        n, d = Xa.shape
        self.classes_ = np.unique(ya)
        k_cnt = len(self.classes_)
        self.log_priors_ = np.empty(k_cnt, dtype=np.float64)
        self.means_ = np.empty((k_cnt, d), dtype=np.float64)
        self.covs_ = []
        self.chols_ = []
        self.logdets_ = np.empty(k_cnt, dtype=np.float64)
        eye = np.eye(d, dtype=np.float64)
        for i, c in enumerate(self.classes_):
            Xk = Xa[ya == c]
            self.log_priors_[i] = math.log(len(Xk) / n)
            mu = np.mean(Xk, axis=0)
            self.means_[i] = mu
            Xc = Xk - mu
            cov_k = (Xc.T @ Xc) / max(len(Xk) - 1, 1) + self.reg * eye
            chol_k = np.linalg.cholesky(cov_k)
            self.covs_.append(cov_k)
            self.chols_.append(chol_k)
            self.logdets_[i] = 2.0 * float(np.sum(np.log(np.diag(chol_k))))
        return self

    def predict_log_proba(self, X):
        """Return normalized log-posterior probabilities of shape (n, K) using quadratic scores and logsumexp."""
        Xa = np.asarray(X, dtype=np.float64)
        n = Xa.shape[0]
        k_cnt = len(self.classes_)
        log_joint = np.empty((n, k_cnt), dtype=np.float64)
        for i in range(k_cnt):
            diff = Xa - self.means_[i]
            z = np.linalg.solve(self.chols_[i], diff.T)
            quad = np.sum(z * z, axis=0)
            log_joint[:, i] = self.log_priors_[i] - 0.5 * self.logdets_[i] - 0.5 * quad
        return log_joint - logsumexp(log_joint, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]
