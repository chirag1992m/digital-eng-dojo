import math
import numpy as np


class WelfordStats:
    """Single-pass numerically stable streaming mean, variance, skewness, and excess kurtosis
    via the Welford / Chan / Pébay recurrence.
    """

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.m3 = 0.0
        self.m4 = 0.0

    def update(self, x):
        """Incorporate one scalar observation x in O(1) time and O(1) memory."""
        # TODO 1: Pébay/Welford update for n, mean, m2, m3, m4
        raise NotImplementedError

    def update_batch(self, xs):
        """Incorporate an iterable or 1-D array of observations."""
        for v in xs:
            self.update(v)
        return self

    def variance(self, ddof=1):
        """Sample variance (ddof=1) or population variance (ddof=0)."""
        # TODO 2: return m2 / (n - ddof), or 0.0 if n <= ddof
        raise NotImplementedError

    def std(self, ddof=1):
        return math.sqrt(max(0.0, self.variance(ddof=ddof)))

    def skewness(self):
        """Moment skewness g1 = sqrt(n) * m3 / m2^(3/2). Returns 0.0 if m2 == 0 or n < 3."""
        # TODO 3: compute moment skewness from n, m2, m3
        raise NotImplementedError

    def kurtosis(self, excess=True):
        """Excess kurtosis g2 = n * m4 / m2^2 - 3 (or raw kurtosis if excess=False).
        Returns 0.0 if m2 == 0 or n < 4.
        """
        # TODO 4: compute kurtosis from n, m2, m4
        raise NotImplementedError


def trimmed_mean(x, proportion=0.1):
    """Symmetric trimmed mean: discard floor(proportion * n) smallest and largest entries."""
    # TODO 5: sort x, slice off k = int(proportion * n) from both tails, return float mean
    raise NotImplementedError


def median_of_means(x, num_blocks=11):
    """Sub-Gaussian robust mean estimator: split x into `num_blocks` blocks,
    compute the mean of each block, and return the median of the block means.
    """
    # TODO 6: split x into min(num_blocks, len(x)) blocks via np.array_split and return median of block means
    raise NotImplementedError
