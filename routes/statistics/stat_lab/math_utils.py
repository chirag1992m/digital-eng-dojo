"""Pure Python + NumPy special functions and statistical distribution utilities (no SciPy required)."""
import math
import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _as_float(x):
    return np.asarray(x, dtype=np.float64)


def logsumexp(a, axis=None, keepdims=False):
    a = np.asarray(a, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)
    out = m_safe + np.log(np.maximum(s, 1e-300))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return float(out) if out.ndim == 0 else out


def sigmoid(x):
    x = _as_float(x)
    pos = x >= 0
    z = np.empty_like(x, dtype=np.float64)
    z[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(np.clip(x[~pos], -500.0, 0.0))
    z[~pos] = ez / (1.0 + ez)
    return float(z) if z.ndim == 0 else z


def log_sigmoid(x):
    x = _as_float(x)
    out = -np.logaddexp(0.0, -x)
    return float(out) if out.ndim == 0 else out


def log_gamma(x):
    arr = _as_float(x)
    if arr.ndim == 0:
        return math.lgamma(float(arr))
    return np.vectorize(math.lgamma, otypes=[np.float64])(arr)


def log_beta(a, b):
    return log_gamma(a) + log_gamma(b) - log_gamma(a + b)


def norm_pdf(x, mu=0.0, sigma=1.0):
    z = (_as_float(x) - mu) / sigma
    out = np.exp(-0.5 * z * z) / (_SQRT2PI * sigma)
    return float(out) if out.ndim == 0 else out


def norm_cdf(x, mu=0.0, sigma=1.0):
    z = (_as_float(x) - mu) / (sigma * _SQRT2)
    if z.ndim == 0:
        return 0.5 * (1.0 + math.erf(float(z)))
    erf_v = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * (1.0 + erf_v(z))


def norm_sf(x, mu=0.0, sigma=1.0):
    z = (_as_float(x) - mu) / (sigma * _SQRT2)
    if z.ndim == 0:
        return 0.5 * math.erfc(float(z))
    erfc_v = np.vectorize(math.erfc, otypes=[np.float64])
    return 0.5 * erfc_v(z)


def _norm_ppf_scalar(p):
    """Acklam's rational approximation to the standard normal inverse CDF (< 1.15e-9 error)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def norm_ppf(p, mu=0.0, sigma=1.0):
    arr = _as_float(p)
    if arr.ndim == 0:
        return mu + sigma * _norm_ppf_scalar(float(arr))
    return mu + sigma * np.vectorize(_norm_ppf_scalar, otypes=[np.float64])(arr)


def regularized_gamma_p(a, x):
    """Lower regularized incomplete gamma P(a, x) via series or Lentz continued fraction."""
    a, x = float(a), float(x)
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        return min(1.0, max(0.0, total * math.exp(-x + a * math.log(x) - gln)))
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return min(1.0, max(0.0, 1.0 - q))


def regularized_gamma_q(a, x):
    return max(0.0, min(1.0, 1.0 - regularized_gamma_p(a, x)))


def chi2_cdf(x, df):
    return regularized_gamma_p(0.5 * df, 0.5 * max(0.0, float(x)))


def chi2_sf(x, df):
    return regularized_gamma_q(0.5 * df, 0.5 * max(0.0, float(x)))


def _betacf(a, b, x):
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def regularized_beta_i(x, a, b):
    """Regularized incomplete beta function I_x(a, b)."""
    x, a, b = float(x), float(a), float(b)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def beta_cdf(x, a, b):
    return regularized_beta_i(x, a, b)


def beta_ppf(p, a, b):
    """Inverse Beta CDF via bracketed bisection to 1e-10 precision."""
    p, a, b = float(p), float(a), float(b)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if regularized_beta_i(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    return 0.5 * (lo + hi)


def t_cdf(t, df):
    t, df = float(t), float(df)
    x = df / (df + t * t)
    ib = regularized_beta_i(x, 0.5 * df, 0.5)
    return 1.0 - 0.5 * ib if t >= 0.0 else 0.5 * ib


def t_sf(t, df):
    return 1.0 - t_cdf(t, df)


def t_two_sided_p(t, df):
    t, df = abs(float(t)), float(df)
    x = df / (df + t * t)
    return min(1.0, max(0.0, regularized_beta_i(x, 0.5 * df, 0.5)))


def t_ppf(p, df):
    p, df = float(p), float(df)
    if p == 0.5:
        return 0.0
    sign = 1.0 if p > 0.5 else -1.0
    target = p if p > 0.5 else 1.0 - p
    lo, hi = 0.0, max(2.0, abs(_norm_ppf_scalar(target)) * 2.0)
    while t_cdf(hi, df) < target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return sign * 0.5 * (lo + hi)


def f_sf(x, d1, d2):
    x, d1, d2 = float(x), float(d1), float(d2)
    if x <= 0.0:
        return 1.0
    z = d2 / (d2 + d1 * x)
    return regularized_beta_i(z, 0.5 * d2, 0.5 * d1)


def rankdata(x):
    """Average ranks (1-indexed) handling ties identically to scipy.stats.rankdata."""
    arr = _as_float(x)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks
