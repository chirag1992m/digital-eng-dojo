import numpy as np


def ols_fit(X, y):
    """Fit OLS via reduced QR decomposition.

    Args:
        X: (n, p) design matrix (include intercept column if desired).
        y: (n,) target vector.

    Returns:
        beta: (p,) estimated coefficients.
        residuals: (n,) vector y - X @ beta.
        leverage: (n,) diagonal h_ii of the hat matrix H = X (X'X)^-1 X'.
    """
    # TODO 1: compute reduced QR of X, solve R @ beta = Q.T @ y, compute residuals and leverage = sum(Q^2, axis=1)
    raise NotImplementedError


def hc3_se(X, residuals, leverage):
    """Classical homoskedastic SEs vs MacKinnon-White HC3 sandwich SEs.

    Args:
        X: (n, p) design matrix.
        residuals: (n,) OLS residuals e_i.
        leverage: (n,) hat matrix diagonal h_ii.

    Returns:
        se_classical: (p,) classical homoskedastic standard errors.
        se_hc3: (p,) HC3 heteroskedasticity-robust sandwich standard errors.
    """
    # TODO 2: compute (X'X)^-1, classical s^2 * (X'X)^-1, and HC3 sandwich with weights e_i^2 / (1 - h_ii)^2
    raise NotImplementedError


def cooks_distance(residuals, leverage, p):
    """Cook's distance D_i = (e_i^2 / (p * s^2)) * (h_ii / (1 - h_ii)^2).

    Args:
        residuals: (n,) OLS residuals.
        leverage: (n,) hat diagonal h_ii.
        p: number of regression parameters (columns of X).

    Returns:
        (n,) array of Cook's distances.
    """
    # TODO 3: compute s^2 = sum(e^2) / (n - p) and Cook's D for each observation
    raise NotImplementedError


def vif(X):
    """Variance Inflation Factor 1 / (1 - R_j^2) for each non-intercept feature column.

    Args:
        X: (n, k) matrix of predictor columns (no constant intercept column).

    Returns:
        (k,) array of VIF values (>= 1.0).
    """
    # TODO 4: for each column j, regress X[:, j] on an intercept + the remaining columns to get R_j^2
    raise NotImplementedError
