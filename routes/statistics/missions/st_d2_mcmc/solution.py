import math
import numpy as np


def metropolis_hastings(log_prob, init, step_size, n_steps, burn_in=0, seed=0):
    """Symmetric Gaussian random-walk Metropolis-Hastings in log-space.

    Args:
        log_prob: callable taking a 1D ndarray of shape (d,) and returning log density (float).
        init: 1D array-like initial state of shape (d,).
        step_size: isotropic Gaussian proposal standard deviation (> 0).
        n_steps: number of post-burn-in draws to record.
        burn_in: number of initial steps to discard.
        seed: RNG seed for np.random.default_rng.

    Returns:
        (samples, accept_rate): samples has shape (n_steps, d); accept_rate is the
        fraction of accepted proposals over the recorded n_steps iterations.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(init, dtype=np.float64).copy()
    if x.ndim == 0:
        x = x.reshape(1)
    d = x.shape[0]
    samples = np.empty((n_steps, d), dtype=np.float64)
    cur_lp = float(log_prob(x))
    accepts = 0

    for t in range(burn_in + n_steps):
        prop = x + rng.normal(0.0, step_size, size=d)
        prop_lp = float(log_prob(prop))
        log_alpha = prop_lp - cur_lp
        if math.isfinite(prop_lp) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha):
            x = prop
            cur_lp = prop_lp
            if t >= burn_in:
                accepts += 1
        if t >= burn_in:
            samples[t - burn_in] = x

    accept_rate = float(accepts / max(1, n_steps))
    return samples, accept_rate


def effective_sample_size(chain):
    """Estimate Effective Sample Size (ESS) of a 1D chain via Geyer's initial positive sequence.

    Uses autocorrelation rho_k and sums consecutive pairs P_m = rho[2m] + rho[2m+1]
    while P_m > 0, giving integrated autocorrelation time tau = -1 + 2 * sum(P_m)
    and ESS = N / tau (clamped to [1, N]).
    """
    x = np.asarray(chain, dtype=np.float64)
    n = x.size
    if n < 2:
        return float(max(n, 0))
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc))
    if var <= 0.0:
        return 1.0

    m = 1 << (2 * n - 1).bit_length()
    fft_x = np.fft.rfft(xc, n=m)
    acf = np.fft.irfft(fft_x * np.conj(fft_x), n=m)[:n]
    rho = acf / acf[0]

    pair_sum = 0.0
    k = 0
    while 2 * k + 1 < n:
        p_k = float(rho[2 * k] + rho[2 * k + 1])
        if p_k <= 0.0:
            break
        pair_sum += p_k
        k += 1

    tau = max(1.0, -1.0 + 2.0 * pair_sum)
    return float(min(n, max(1.0, n / tau)))


def split_rhat(chains):
    """Gelman-Rubin split-R-hat across M >= 2 chains of shape (M, N).

    Splits each chain into two equal halves of length n = N // 2 (giving 2M half-chains),
    computes between-chain variance B and within-chain variance W, and returns
    sqrt(((n - 1) / n * W + B / n) / W).
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("chains must have shape (M, N) with M >= 2")
    n = arr.shape[1] // 2
    if n < 2:
        raise ValueError("each chain must have length N >= 4 to split")
    first_half = arr[:, :n]
    second_half = arr[:, n:2 * n]
    halves = np.concatenate([first_half, second_half], axis=0)

    half_means = np.mean(halves, axis=1)
    half_vars = np.var(halves, axis=1, ddof=1)
    b = n * float(np.var(half_means, ddof=1))
    w = float(np.mean(half_vars))
    if w <= 0.0:
        return 1.0 if b <= 0.0 else float("inf")
    var_hat = ((n - 1.0) / n) * w + b / n
    return float(math.sqrt(var_hat / w))
