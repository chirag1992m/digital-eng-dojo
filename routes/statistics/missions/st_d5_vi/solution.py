import math
import numpy as np


def gaussian_elbo_exact(mu_q, log_sd_q, target_mean, target_prec):
    """Exact analytical ELBO = E_q[log p(z)] + H(q) for factorized Gaussian q = prod N(mu_i, sd_i^2)
    approximating normalized multivariate Normal p(z) = N(target_mean, target_prec^{-1}).

    Returns a scalar float (equals -KL(q || p) <= 0).
    """
    mu_q = np.asarray(mu_q, dtype=np.float64)
    log_sd_q = np.asarray(log_sd_q, dtype=np.float64)
    target_mean = np.asarray(target_mean, dtype=np.float64)
    target_prec = np.asarray(target_prec, dtype=np.float64)
    d = mu_q.shape[0]

    sign, logdet = np.linalg.slogdet(target_prec)
    if sign <= 0:
        raise ValueError("target_prec must be positive definite")
    diff = mu_q - target_mean
    quad = float(diff @ target_prec @ diff)
    var_q = np.exp(2.0 * log_sd_q)
    trace_term = float(np.sum(np.diag(target_prec) * var_q))
    elbo = 0.5 * float(logdet) - 0.5 * quad - 0.5 * trace_term + 0.5 * d + float(np.sum(log_sd_q))
    return float(elbo)


def mc_elbo_and_grad(mu_q, log_sd_q, log_p_fn, grad_log_p_fn, eps_samples):
    """Unbiased Monte Carlo ELBO and pathwise gradients via the reparameterization trick.

    Args:
        mu_q: shape (d,) variational mean
        log_sd_q: shape (d,) variational log standard deviations
        log_p_fn: callable z (d,) -> float log target density
        grad_log_p_fn: callable z (d,) -> ndarray (d,) gradient of log target density
        eps_samples: shape (S, d) standard normal noise samples

    Returns:
        (elbo, grad_mu, grad_log_sd)
    """
    mu_q = np.asarray(mu_q, dtype=np.float64)
    log_sd_q = np.asarray(log_sd_q, dtype=np.float64)
    eps = np.asarray(eps_samples, dtype=np.float64)
    s_cnt, d = eps.shape
    sd_q = np.exp(log_sd_q)

    lp_vals = np.empty(s_cnt, dtype=np.float64)
    grads = np.empty((s_cnt, d), dtype=np.float64)
    for k in range(s_cnt):
        z_k = mu_q + sd_q * eps[k]
        lp_vals[k] = float(log_p_fn(z_k))
        grads[k] = np.asarray(grad_log_p_fn(z_k), dtype=np.float64)

    entropy = 0.5 * d * (1.0 + math.log(2.0 * math.pi)) + float(np.sum(log_sd_q))
    elbo = float(np.mean(lp_vals)) + entropy
    grad_mu = np.mean(grads, axis=0)
    grad_log_sd = np.mean(grads * (sd_q[None, :] * eps), axis=0) + 1.0
    return elbo, grad_mu, grad_log_sd


def fit_mean_field_vi(log_p_fn, grad_log_p_fn, d, steps=200, lr=0.05, n_mc=32, seed=0):
    """Maximize ELBO for a d-dimensional mean-field Gaussian using reparameterized gradients.

    Returns (mu_q, sd_q, elbo_history) where mu_q and sd_q have shape (d,) and
    elbo_history is a 1D ndarray of length `steps`.
    """
    rng = np.random.default_rng(seed)
    mu_q = np.zeros(d, dtype=np.float64)
    log_sd_q = np.zeros(d, dtype=np.float64)
    history = np.empty(steps, dtype=np.float64)

    m_mu = np.zeros(d, dtype=np.float64)
    v_mu = np.zeros(d, dtype=np.float64)
    m_ls = np.zeros(d, dtype=np.float64)
    v_ls = np.zeros(d, dtype=np.float64)
    b1, b2, eps_adam = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        eps = rng.normal(0.0, 1.0, size=(n_mc, d))
        elbo, g_mu, g_ls = mc_elbo_and_grad(mu_q, log_sd_q, log_p_fn, grad_log_p_fn, eps)
        history[t - 1] = elbo

        m_mu = b1 * m_mu + (1.0 - b1) * g_mu
        v_mu = b2 * v_mu + (1.0 - b2) * (g_mu * g_mu)
        m_ls = b1 * m_ls + (1.0 - b1) * g_ls
        v_ls = b2 * v_ls + (1.0 - b2) * (g_ls * g_ls)

        m_mu_hat = m_mu / (1.0 - b1 ** t)
        v_mu_hat = v_mu / (1.0 - b2 ** t)
        m_ls_hat = m_ls / (1.0 - b1 ** t)
        v_ls_hat = v_ls / (1.0 - b2 ** t)

        step_lr = lr / math.sqrt(1.0 + 0.02 * (t - 1))
        mu_q = mu_q + step_lr * m_mu_hat / (np.sqrt(v_mu_hat) + eps_adam)
        log_sd_q = log_sd_q + step_lr * m_ls_hat / (np.sqrt(v_ls_hat) + eps_adam)

    return mu_q, np.exp(log_sd_q), history
