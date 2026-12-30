import numpy as np


def bonferroni(pvals, alpha=0.05):
    """Bonferroni FWER adjustment.

    Returns (reject, adj_pvals) preserving the original order of pvals:
      - reject: 1D boolean numpy array
      - adj_pvals: 1D float64 numpy array equal to min(1.0, p * m)
    """
    # TODO 1: scale p-values by m, cap at 1.0, and return (adj <= alpha, adj)
    raise NotImplementedError


def holm_bonferroni(pvals, alpha=0.05):
    """Holm-Bonferroni step-down FWER control.

    Sort p-values ascending, multiply p_(i) by (m - i) for i = 0..m-1,
    take the cumulative maximum to enforce step-down monotonicity, cap at 1.0,
    and map back to the original order.
    Returns (reject, adj_pvals).
    """
    # TODO 2: implement step-down Holm-Bonferroni preserving original order
    raise NotImplementedError


def benjamini_hochberg(pvals, q=0.05):
    """Benjamini-Hochberg step-up FDR control.

    Sort p-values ascending, multiply p_(i) by m / (i + 1) for i = 0..m-1,
    take the cumulative minimum from the right to enforce step-up monotonicity,
    cap at 1.0, and map back to the original order.
    Returns (reject, qvals).
    """
    # TODO 3: implement step-up Benjamini-Hochberg preserving original order
    raise NotImplementedError
