import numpy as np
from cml_lab.utils import sigmoid


def expected_calibration_error(y_true, probs, n_bins=10):
    """Expected Calibration Error across n_bins equal-width bins on [0, 1].

    Returns (ece, bin_acc, bin_conf) where:
      - ece: float, weighted sum of |acc(B_m) - conf(B_m)| by |B_m| / n.
      - bin_acc: float64 array of shape (n_bins,), empirical positive rate per bin (np.nan if empty).
      - bin_conf: float64 array of shape (n_bins,), mean predicted prob per bin (np.nan if empty).
    """
    # TODO 1: bin probs into 0..n_bins-1 (including 1.0 in last bin), compute per-bin acc/conf and weighted ECE
    raise NotImplementedError


def brier_decomposition(y_true, probs, n_bins=10):
    """Murphy (1973) decomposition of the Brier score into Reliability, Resolution, and Uncertainty.

    Verifies brier ~= reliability - resolution + uncertainty (exact when probs are constant within bins).
    Returns (brier, reliability, resolution, uncertainty) as floats.
    """
    # TODO 2: compute exact Brier score and binned reliability, resolution, and base-rate uncertainty
    raise NotImplementedError


def platt_scaling_fit(scores, y_true):
    """Fit 2-parameter Platt sigmoid P(y=1 | s) = sigmoid(a * s + b) via Newton-Raphson (IRLS).

    Returns (a, b) as floats.
    """
    # TODO 3: minimize binary cross-entropy over (a, b) with tiny ridge (1e-6) for numerical stability
    raise NotImplementedError


def isotonic_pava(x, y):
    """Pool Adjacent Violators Algorithm (PAVA) for monotonically non-decreasing regression.

    Sorts inputs by x, collapses identical x values, and merges adjacent violating blocks
    in a single O(n) stack pass.
    Returns (x_sorted, y_iso) as 1-D float64 arrays of length len(x), ready for np.interp.
    """
    # TODO 4: sort by x, merge tied x into initial blocks, run O(n) PAVA stack pass, expand to (x_sorted, y_iso)
    raise NotImplementedError
