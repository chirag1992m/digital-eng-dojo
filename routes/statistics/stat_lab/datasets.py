"""Deterministic synthetic statistical datasets used across Statistics & Probability experiments."""
import numpy as np


def make_ab_with_pre_metric(n_per_arm=2000, lift=0.35, rho=0.75, noise_sd=3.0, seed=0):
    """Simulate an A/B test with a correlated pre-experiment covariate X and outcome Y."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    treat = np.zeros(n, dtype=np.int64)
    treat[n_per_arm:] = 1
    rng.shuffle(treat)
    x_pre = rng.normal(50.0, 10.0, size=n)
    beta = rho * (noise_sd / 10.0) / max(np.sqrt(max(1.0 - rho * rho, 1e-6)), 1e-6)
    eps = rng.normal(0.0, noise_sd, size=n)
    y = 20.0 + beta * (x_pre - 50.0) + lift * treat + eps
    return x_pre, y, treat


def make_eight_schools():
    """Classic Rubin (1981) / Gelman BDA3 Eight Schools SAT coaching benchmark."""
    names = ["School A", "School B", "School C", "School D",
             "School E", "School F", "School G", "School H"]
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64)
    return names, y, sigma


def make_efron_morris_baseball():
    """Efron & Morris (1975) 18 MLB players: first 45 at-bats vs true rest-of-season batting average."""
    hits45 = np.array([18, 17, 16, 15, 14, 14, 13, 12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7], dtype=np.float64)
    y_early = hits45 / 45.0
    y_rest = np.array([
        0.346, 0.298, 0.276, 0.222, 0.273, 0.270, 0.263, 0.210, 0.269,
        0.230, 0.264, 0.256, 0.303, 0.264, 0.226, 0.285, 0.316, 0.200,
    ], dtype=np.float64)
    return y_early, y_rest, 45


def make_confounded_observational(n=1500, true_ate=2.0, seed=0):
    """Observational cohort with observed confounders X, treatment A, outcome Y, and a post-treatment collider C."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 3))
    logits = 0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 2]
    p_true = 1.0 / (1.0 + np.exp(-logits))
    A = (rng.random(n) < p_true).astype(np.float64)
    mu0 = 1.5 + 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.6 * X[:, 2] + 0.5 * (X[:, 0] ** 2)
    Y = mu0 + true_ate * A + rng.normal(0.0, 1.0, size=n)
    collider = 1.4 * A + 1.1 * Y + rng.normal(0.0, 0.8, size=n)
    return X, A, Y, p_true, collider


def make_survival_cohort(n=400, hazard_ratio=0.55, seed=0):
    """Right-censored two-arm survival cohort (control vs treatment with proportional hazards)."""
    rng = np.random.default_rng(seed)
    arm = np.zeros(n, dtype=np.int64)
    arm[n // 2:] = 1
    base_rate = 0.08
    rates = np.where(arm == 1, base_rate * hazard_ratio, base_rate)
    event_time = rng.exponential(1.0 / rates)
    censor_time = rng.uniform(5.0, 22.0, size=n)
    obs_time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(np.int64)
    return obs_time, event, arm
