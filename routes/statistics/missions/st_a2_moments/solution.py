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
        val = float(x)
        n1 = self.n
        self.n += 1
        n = self.n
        delta = val - self.mean
        delta_n = delta / n
        delta_n2 = delta_n * delta_n
        term1 = delta * delta_n * n1
        self.mean += delta_n
        self.m4 += (
            term1 * delta_n2 * (n * n - 3 * n + 3)
            + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3
        )
        self.m3 += term1 * delta_n * (n - 2) - 3.0 * delta_n * self.m2
        self.m2 += term1

    def update_batch(self, xs):
        """Incorporate an iterable or 1-D array of observations."""
        for v in xs:
            self.update(v)
        return self

    def variance(self, ddof=1):
        """Sample variance (ddof=1) or population variance (ddof=0)."""
        if self.n <= ddof:
            return 0.0
        return float(self.m2 / (self.n - ddof))

    def std(self, ddof=1):
        return math.sqrt(max(0.0, self.variance(ddof=ddof)))

    def skewness(self):
        """Moment skewness g1 = sqrt(n) * m3 / m2^(3/2). Returns 0.0 if m2 == 0 or n < 3."""
        if self.n < 3 or self.m2 <= 0.0:
            return 0.0
        return float(math.sqrt(self.n) * self.m3 / (self.m2 ** 1.5))

    def kurtosis(self, excess=True):
        """Excess kurtosis g2 = n * m4 / m2^2 - 3 (or raw kurtosis if excess=False).
        Returns 0.0 if m2 == 0 or n < 4.
        """
        if self.n < 4 or self.m2 <= 0.0:
            return 0.0
        raw = float(self.n * self.m4 / (self.m2 * self.m2))
        return raw - 3.0 if excess else raw


def trimmed_mean(x, proportion=0.1):
    """Symmetric trimmed mean: discard floor(proportion * n) smallest and largest entries."""
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = len(arr)
    k = int(math.floor(proportion * n))
    if k == 0:
        return float(np.mean(arr))
    if 2 * k >= n:
        return float(np.median(arr))
    return float(np.mean(arr[k : n - k]))


def median_of_means(x, num_blocks=11):
    """Sub-Gaussian robust mean estimator: split x into `num_blocks` blocks,
    compute the mean of each block, and return the median of the block means.
    """
    arr = np.asarray(x, dtype=np.float64)
    b = max(1, min(int(num_blocks), len(arr)))
    blocks = np.array_split(arr, b)
    block_means = np.array([float(np.mean(blk)) for blk in blocks], dtype=np.float64)
    return float(np.median(block_means))
