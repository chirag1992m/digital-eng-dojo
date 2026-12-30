import math
import numpy as np
from stat_lab.math_utils import t_two_sided_p


def cuped_theta(y, x):
    """Compute the optimal pooled CUPED coefficient theta = Cov(Y, X) / Var(X).

    Returns 0.0 if Var(X) == 0.
    """
    # TODO 1: compute Cov(y, x) / Var(x) over the pooled arrays
    raise NotImplementedError


def cuped_adjust(y, x, theta=None):
    """Return CUPED-adjusted outcomes: y - theta * (x - mean(x)).

    If theta is None, estimate it with cuped_theta(y, x).
    """
    # TODO 2: subtract theta * (x - mean(x)) from y
    raise NotImplementedError


def cuped_ab_test(y_ctrl, x_ctrl, y_trt, x_trt):
    """Run a two-arm CUPED A/B test using a single pooled theta and pooled mean(X).

    Returns (lift, se_raw, se_cuped, variance_reduction, p_raw, p_cuped) where:
      - lift = mean(y_trt_adj) - mean(y_ctrl_adj)
      - se_raw, se_cuped = Welch standard errors of the difference in means
      - variance_reduction = 1 - (se_cuped^2 / se_raw^2)
      - p_raw, p_cuped = two-sided Welch t-test p-values (using t_two_sided_p)
    """
    # TODO 3: pool both arms to fit theta and adjust, split back, compute Welch SEs, variance reduction, and p-values
    raise NotImplementedError
