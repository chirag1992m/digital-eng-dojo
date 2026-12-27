META = dict(
    act=1, n=3, year=1941, title="Sums converge, tails rebel", tag="CLT, Berry-Esseen & concentration bounds",
    minutes=15, concepts=["clt"], models="",
    brief="""
The **Central Limit Theorem** promises that standardized averages converge to $\\mathcal{N}(0, 1)$, yet it says nothing about *how fast* — or what happens when variance is infinite. Meanwhile, **concentration inequalities** give finite-sample guarantees on tail probabilities without ever invoking asymptotics.

Implement four core tools:

1. `clt_z_scores(samples_2d, mu, sigma)` — standardized sample means $\\sqrt{n}(\\bar{X} - \\mu)/\\sigma$ across rows of a `(num_trials, n)` sample matrix.
2. `ks_distance_to_normal(z)` — exact Kolmogorov–Smirnov distance $\\sup_t |F_m(t) - \\Phi(t)|$ against `stat_lab.math_utils.norm_cdf`.
3. `chebyshev_bound(n, eps, var)` — two-sided variance-based tail bound $\\min(1, \\text{var} / (n \\varepsilon^2))$.
4. `hoeffding_bound(n, eps, a=0.0, b=1.0)` — two-sided exponential bound $\\min(1, 2 \\exp(-2 n \\varepsilon^2 / (b - a)^2))$ for bounded variables in $[a, b]$.
""",
    refs=[],
    reads=[
        dict(t="Blitzstein & Hwang — Introduction to Probability, Ch. 10 (Inequalities & Limit Theorems)", u="https://projects.iq.harvard.edu/stat110/home"),
        dict(t="Wasserman — All of Statistics, Ch. 4–5 (Inequalities & Convergence)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Seeing Theory — Probability Distributions & CLT", u="https://seeing-theory.brown.edu/probability-distributions/index.html"),
    ],
    hints=[
        "`clt_z_scores`: `means = np.mean(samples_2d, axis=1)`, `n = samples_2d.shape[1]`, then `(means - mu) / (sigma / math.sqrt(n))`.",
        "`ks_distance_to_normal`: sort `z`, compute `u = norm_cdf(z_sorted)` and check BOTH sides of every jump: `max(i/m - u_i)` and `max(u_i - (i-1)/m)` for `i = 1..m`.",
        "Both `chebyshev_bound` and `hoeffding_bound` return two-sided upper bounds on `P(|Xbar - mu| >= eps)`, clamped to `[0.0, 1.0]`.",
    ],
    predict=[
        dict(id="pareto_ks", q="At `n = 128`, Uniform(0, 1) sample means have KS distance ~0.015 from N(0, 1). What is the KS distance from N(0, 1) for heavy-tailed **Pareto(α = 2.2)** (finite variance, infinite 3rd moment)?", lo=0.0, hi=0.45, step=0.01, start=0.04, tol=0.08, unit="KS"),
        dict(id="hoeffding_200", q="For `n = 200` fair coin flips (`Bernoulli(0.5)`), Chebyshev bounds `P(|p̂ − 0.5| ≥ 0.1)` at **12.5%**. What upper bound does **Hoeffding's inequality** give?", lo=0.0, hi=30.0, step=0.2, start=10.0, tol=4.0, unit="%"),
    ],
    knobs=[dict(id="eps", label="Deviation threshold eps", options=[0.05, 0.1, 0.2], default=0.1)],
    goal="Uniform and Exponential converge toward N(0,1) (KS < 0.05 at n=256), Cauchy rebels (KS > 0.30), and Hoeffding beats Chebyshev at large n while upper-bounding empirical tails.",
    debrief="""
The **"n = 30 is enough for CLT"** rule of thumb is dangerously distribution-dependent:

- **Uniform(0, 1)** is symmetric and bounded; by `n = 4` its sample mean is already practically Gaussian.
- **Exponential(1)** is skewed with finite third moment, so Berry–Esseen guarantees `O(1 / √n)` KS decay — noticeable skewness at `n = 16`, clean by `n = 128`.
- **Pareto(α = 2.2)** *does* satisfy the CLT (variance is finite!), yet its third moment is infinite. Even at `n = 128–256`, the empirical distribution of standardized means sits noticeably far from `N(0, 1)`.
- **Cauchy(0, 1)** has infinite mean and variance. The average of `n` Cauchy variables is still Cauchy(0, 1), so scaling by `√n` makes it *diverge* rather than converge.

On bounded random variables (`Bernoulli(0.5)`), **Markov's inequality** doesn't even decay with `n`, **Chebyshev** decays algebraically as `1 / n` (12.5% at `n = 200`), and **Hoeffding** decays exponentially as `2 exp(-2 n ε²)` (3.66% at `n = 200`, 0.07% at `n = 400`) — vastly tighter once `n ε²` grows, while still remaining a valid non-asymptotic upper bound above the empirical tail probability.

**On real data.** Means of real wine alcohol readings are close to normal at `n = 5` (KS distance **0.04**). Means of earthquake energies are still far from it at `n = 80` (**0.26**), and need about `n = 1280` to come as close (**0.035**). The theorem holds for both, but it does not say how long you have to wait. (With 2,000 simulated means, distances near 0.02 are just sampling noise.)
""",
)
