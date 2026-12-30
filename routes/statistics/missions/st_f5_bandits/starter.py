"""Multi-armed Bernoulli bandits: epsilon-greedy, UCB1, and Beta Thompson Sampling."""
import numpy as np


def run_eps_greedy(probs, T, eps=0.1, seed=0):
    """Run epsilon-greedy for T rounds on Bernoulli arms `probs`.

    Play each arm once first (t < K), then with probability eps pick a uniform random arm,
    otherwise pick argmax of empirical means.
    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    # TODO 1: simulate epsilon-greedy tracking expected pseudo-regret max(probs) - probs[arm].
    raise NotImplementedError


def run_ucb1(probs, T, c=1.414, seed=0):
    """Run UCB1 for T rounds on Bernoulli arms `probs`.

    Play each arm once first (t < K), then pick argmax(mean_i + c * sqrt(ln(t + 1) / n_i)).
    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    # TODO 2: simulate UCB1 with optimistic upper confidence bounds.
    raise NotImplementedError


def run_thompson_beta(probs, T, seed=0):
    """Run Beta(1 + s_i, 1 + f_i) Thompson Sampling for T rounds on Bernoulli arms `probs`.

    Returns (cumulative_regret, arm_counts) of shapes (T,) and (K,).
    """
    # TODO 3: draw theta_i ~ Beta(1 + successes_i, 1 + failures_i), play argmax, and update posterior.
    raise NotImplementedError
