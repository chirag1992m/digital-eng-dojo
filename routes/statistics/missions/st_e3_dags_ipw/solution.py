import numpy as np


def naive_ate(Y, A):
    """Unadjusted difference in means E[Y | A=1] - E[Y | A=0]."""
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    return float(np.mean(Y[A == 1]) - np.mean(Y[A == 0]))


def ipw_hajek(Y, A, e, clip=0.02):
    """Stabilized (Hajek) Inverse Probability Weighted ATE with propensity clipping."""
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    e_c = np.clip(np.asarray(e, dtype=np.float64), clip, 1.0 - clip)
    w1 = A / e_c
    w0 = (1.0 - A) / (1.0 - e_c)
    return float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))


def outcome_regression_ate(X, A, Y):
    """T-learner outcome regression: separate linear OLS models for A=1 and A=0."""
    X = np.asarray(X, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    Xd = np.column_stack([np.ones(len(Y), dtype=np.float64), X])
    b1 = np.linalg.lstsq(Xd[A == 1], Y[A == 1], rcond=None)[0]
    b0 = np.linalg.lstsq(Xd[A == 0], Y[A == 0], rcond=None)[0]
    mu1 = Xd @ b1
    mu0 = Xd @ b0
    return float(np.mean(mu1 - mu0)), mu1, mu0


def aipw_ate(Y, A, e, mu1, mu0, clip=0.02):
    """Robins-Rotnitzky-Zhao Doubly Robust Augmented IPW estimator and influence-function SE."""
    Y = np.asarray(Y, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    e_c = np.clip(np.asarray(e, dtype=np.float64), clip, 1.0 - clip)
    mu1 = np.asarray(mu1, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    psi = (mu1 - mu0) + A * (Y - mu1) / e_c - (1.0 - A) * (Y - mu0) / (1.0 - e_c)
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    return ate, se
