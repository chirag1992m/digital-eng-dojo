import math
import numpy as np


def _make_mvnorm(mean, cov):
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    prec = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(prec)
    d = mean.shape[0]
    const = -0.5 * d * math.log(2.0 * math.pi) + 0.5 * float(logdet)

    def log_p(z):
        diff = z - mean
        return const - 0.5 * float(diff @ prec @ diff)

    def grad_log_p(z):
        return -(prec @ (z - mean))

    return prec, log_p, grad_log_p


def test_gaussian_elbo_exact_and_optimum(m):
    """Exact ELBO equals 0 when q == p, is strictly negative otherwise, and peaks at var = 1 - rho^2"""
    mean = np.array([1.0, -2.0])
    cov_diag = np.diag([4.0, 0.25])
    prec_diag = np.linalg.inv(cov_diag)
    elbo_match = m.gaussian_elbo_exact(mean, np.log(np.array([2.0, 0.5])), mean, prec_diag)
    assert abs(elbo_match) < 1e-10, f"when q == p, ELBO must be 0.0, got {elbo_match:.6f}"
    elbo_off = m.gaussian_elbo_exact(mean + 0.3, np.log(np.array([1.5, 0.8])), mean, prec_diag)
    assert elbo_off < -1e-2, f"mismatched q must have strictly negative ELBO, got {elbo_off:.6f}"

    # Correlated 2D Gaussian: optimal mean-field variance is 1 - rho^2, optimal ELBO is 0.5 * log(1 - rho^2)
    rho = 0.8
    cov = np.array([[1.0, rho], [rho, 1.0]])
    prec = np.linalg.inv(cov)
    opt_log_sd = np.full(2, 0.5 * math.log(1.0 - rho * rho))
    elbo_opt = m.gaussian_elbo_exact(mean, opt_log_sd, mean, prec)
    want_opt = 0.5 * math.log(1.0 - rho * rho)
    assert abs(elbo_opt - want_opt) < 1e-10, f"expected optimal ELBO {want_opt:.6f}, got {elbo_opt:.6f}"
    # Using true marginal variance (sd = 1) gives LOWER ELBO than the collapsed mean-field optimum!
    elbo_true_var = m.gaussian_elbo_exact(mean, np.zeros(2), mean, prec)
    assert elbo_opt > elbo_true_var + 0.1, "mean-field ELBO must prefer collapsed variance 1-rho^2 over true variance 1"


def test_mc_elbo_and_grad_matches_finite_diff(m):
    """Reparameterization pathwise gradients match finite differences on fixed eps_samples"""
    mean = np.array([0.7, -1.2])
    cov = np.array([[1.0, 0.75], [0.75, 1.0]])
    prec, log_p, grad_log_p = _make_mvnorm(mean, cov)

    rng = np.random.default_rng(3)
    eps = rng.normal(0.0, 1.0, size=(24, 2))
    mu_q = np.array([0.2, -0.4])
    log_sd_q = np.array([-0.2, 0.1])

    elbo, g_mu, g_ls = m.mc_elbo_and_grad(mu_q, log_sd_q, log_p, grad_log_p, eps)
    h = 1e-6
    for i in range(2):
        dm = np.zeros(2)
        dm[i] = h
        ep = m.mc_elbo_and_grad(mu_q + dm, log_sd_q, log_p, grad_log_p, eps)[0]
        em = m.mc_elbo_and_grad(mu_q - dm, log_sd_q, log_p, grad_log_p, eps)[0]
        assert abs(g_mu[i] - (ep - em) / (2 * h)) < 1e-5, f"grad_mu[{i}] mismatch vs finite diff"

        ep2 = m.mc_elbo_and_grad(mu_q, log_sd_q + dm, log_p, grad_log_p, eps)[0]
        em2 = m.mc_elbo_and_grad(mu_q, log_sd_q - dm, log_p, grad_log_p, eps)[0]
        assert abs(g_ls[i] - (ep2 - em2) / (2 * h)) < 1e-5, f"grad_log_sd[{i}] mismatch vs finite diff"

    # Large-S MC ELBO matches analytical ELBO
    big_eps = rng.normal(0.0, 1.0, size=(3000, 2))
    mc_val = m.mc_elbo_and_grad(mu_q, log_sd_q, log_p, grad_log_p, big_eps)[0]
    exact_val = m.gaussian_elbo_exact(mu_q, log_sd_q, mean, prec)
    assert abs(mc_val - exact_val) < 0.08, f"MC ELBO {mc_val:.3f} disagrees with exact {exact_val:.3f}"


def test_fit_mean_field_vi_recovers_mean_and_collapsed_sd(m):
    """fit_mean_field_vi recovers true mean and collapsed marginal SD sqrt(1 - rho^2)"""
    mean = np.array([1.5, -1.0])
    rho = 0.8
    cov = np.array([[1.0, rho], [rho, 1.0]])
    _, log_p, grad_log_p = _make_mvnorm(mean, cov)

    mu_q, sd_q, hist = m.fit_mean_field_vi(log_p, grad_log_p, d=2, steps=260, lr=0.05, n_mc=48, seed=0)
    assert len(hist) == 260
    assert hist[-1] > hist[0] + 1.0, "ELBO should improve substantially during optimization"
    assert np.allclose(mu_q, mean, atol=0.12), f"fitted mean {mu_q} too far from {mean}"
    want_sd = math.sqrt(1.0 - rho * rho)
    assert np.allclose(sd_q, want_sd, atol=0.10), f"fitted SD {sd_q} should collapse near sqrt(1-rho^2) = {want_sd:.3f}"
