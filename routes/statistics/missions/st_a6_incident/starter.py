"""A telemetry pipeline came back with impossible numbers. Nothing crashed. There are three silent bugs."""
import numpy as np


def estimate_ppv(prior, sensitivity, specificity):
    """Positive predictive value P(fraud | alert) for a detector with given sensitivity and specificity."""
    true_pos = prior * sensitivity
    false_pos = prior * (1.0 - specificity)
    return float(true_pos / (true_pos + false_pos))


def streaming_variance(x):
    """Sample variance (ddof=1) of a numeric telemetry stream, stable even on large-offset timestamps."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return 0.0
    sum_x = float(np.sum(arr))
    sum_x2 = float(np.sum(arr * arr))
    return float((sum_x2 - (sum_x * sum_x) / n) / (n - 1))


def overall_conversion_rate(conversions, visits):
    """Aggregate site-wide conversion rate across traffic segments."""
    conv = np.asarray(conversions, dtype=np.float64)
    vis = np.asarray(visits, dtype=np.float64)
    return float(np.mean(conv / vis))
