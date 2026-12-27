"""Multi-armed Bernoulli bandits: epsilon-greedy, UCB1, and Beta Thompson Sampling."""
import numpy as np


def run_eps_greedy(probs, T, eps=0.1, seed=0):
    """Run epsilon-greedy for T rounds on Bernoulli arms `probs`.

    Play each arm once first (t < K), then with probability eps pick a uniform random arm,
    otherwise pick argmax of empirical means.
    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    probs = np.asarray(probs, dtype=np.float64)
    K = len(probs)
    best_p = float(np.max(probs))
    rng = np.random.default_rng(seed)

    counts = np.zeros(K, dtype=np.int64)
    rewards = np.zeros(K, dtype=np.float64)
    cum_regret = np.zeros(T, dtype=np.float64)
    regret = 0.0

    for t in range(T):
        if t < K:
            arm = t
        elif rng.random() < eps:
            arm = int(rng.integers(K))
        else:
            arm = int(np.argmax(rewards / counts))
        r = 1.0 if rng.random() < probs[arm] else 0.0
        counts[arm] += 1
        rewards[arm] += r
        regret += best_p - float(probs[arm])
        cum_regret[t] = regret

    return cum_regret, counts


def run_ucb1(probs, T, c=1.414, seed=0):
    """Run UCB1 for T rounds on Bernoulli arms `probs`.

    Play each arm once first (t < K), then pick argmax(mean_i + c * sqrt(ln(t + 1) / n_i)).
    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    probs = np.asarray(probs, dtype=np.float64)
    K = len(probs)
    best_p = float(np.max(probs))
    rng = np.random.default_rng(seed)

    counts = np.zeros(K, dtype=np.int64)
    rewards = np.zeros(K, dtype=np.float64)
    cum_regret = np.zeros(T, dtype=np.float64)
    regret = 0.0

    for t in range(T):
        if t < K:
            arm = t
        else:
            means = rewards / counts
            bonus = c * np.sqrt(np.log(t + 1.0) / counts)
            arm = int(np.argmax(means + bonus))
        r = 1.0 if rng.random() < probs[arm] else 0.0
        counts[arm] += 1
        rewards[arm] += r
        regret += best_p - float(probs[arm])
        cum_regret[t] = regret

    return cum_regret, counts


def run_thompson_beta(probs, T, seed=0):
    """Run Beta(1 + s_i, 1 + f_i) Thompson Sampling for T rounds on Bernoulli arms `probs`.

    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    probs = np.asarray(probs, dtype=np.float64)
    K = len(probs)
    best_p = float(np.max(probs))
    rng = np.random.default_rng(seed)

    successes = np.zeros(K, dtype=np.float64)
    failures = np.zeros(K, dtype=np.float64)
    counts = np.zeros(K, dtype=np.int64)
    cum_regret = np.zeros(T, dtype=np.float64)
    regret = 0.0

    for t in range(T):
        theta = rng.beta(1.0 + successes, 1.0 + failures)
        arm = int(np.argmax(theta))
        r = 1.0 if rng.random() < probs[arm] else 0.0
        counts[arm] += 1
        if r > 0.5:
            successes[arm] += 1.0
        else:
            failures[arm] += 1.0
        regret += best_p - float(probs[arm])
        cum_regret[t] = regret

    return cum_regret, counts
