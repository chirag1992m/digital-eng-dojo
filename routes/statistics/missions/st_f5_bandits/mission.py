META = dict(
    act=6, n=5, year=2002, title="Explore vs exploit: UCB & Thompson sampling",
    tag="Multi-armed bandits & logarithmic regret",
    minutes=20, concepts=["bandits"],
    models="ad routing, adaptive clinical trials, recommendation systems, and LLM routing",
    brief="""
In a `K`-armed Bernoulli bandit, pulling arm `i` returns reward `1` with unknown probability `p_i` and `0` otherwise. Every pull of a suboptimal arm costs expected **regret** `Δ_i = p* − p_i`, where `p* = max_j p_j`.

A naive `ε`-greedy policy explores uniformly at a fixed rate `ε`, so it pays **linear** `O(T)` regret forever—even after it is 99.99% sure which arm is best. Two principled algorithms achieve optimal **logarithmic** `O(log T)` regret:
1. **UCB1 (Auer et al., 2002):** optimism in the face of uncertainty. Play each arm once, then pick `argmax_i (mean_i + c · √(ln(t) / n_i))`. Under-sampled arms get wide confidence bonuses; clearly suboptimal arms stop being pulled exponentially fast.
2. **Thompson Sampling (1933 / Russo et al.):** probability matching. Maintain an exact conjugate `Beta(1 + s_i, 1 + f_i)` posterior for every arm, draw one sample `θ_i` from each posterior, and play `argmax_i θ_i`.

Implement `run_eps_greedy`, `run_ucb1`, and `run_thompson_beta` in pure NumPy.
""",
    refs=[],
    reads=[
        dict(t="Lattimore & Szepesvári — Bandit Algorithms (free book)", u="https://tor-lattimore.com/downloads/book/book.pdf"),
        dict(t="Lilian Weng (Lil'Log) — The Multi-Armed Bandit Problem and Its Solutions", u="https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/"),
        dict(t="Russo, Van Roy, Kazerouni, Osband & Wen — A Tutorial on Thompson Sampling", u="https://arxiv.org/abs/1707.02038"),
    ],
    hints=[
        "Keep `rng = np.random.default_rng(seed)`, `best_p = float(np.max(probs))`, `counts = np.zeros(K, dtype=np.int64)`, and `cum_regret = np.zeros(T, dtype=np.float64)`. Add `best_p - probs[arm]` to running `regret` on every step.",
        "In `run_ucb1`, play arm `t` for `t < K` so every count is at least 1; for `t >= K`, compute `scores = (rewards / counts) + c * np.sqrt(np.log(t + 1) / counts)` and pick `int(np.argmax(scores))`.",
        "In `run_thompson_beta`, track `successes` and `failures` (both starting at 0), draw `samples = rng.beta(1.0 + successes, 1.0 + failures)`, play `int(np.argmax(samples))`, and increment `successes[arm]` on reward 1 or `failures[arm]` on reward 0.",
    ],
    predict=[
        dict(id="eps_regret", q="Over `T = 2000` rounds on 5 Bernoulli arms `[0.20, 0.32, 0.42, 0.48, 0.56]`, what is the average final cumulative regret of **ε-greedy (`ε = 0.20`)**?", lo=15, hi=140, step=1, start=50, tol=20, unit="regret"),
        dict(id="ts_regret", q="Over the exact same `T = 2000` rounds, what is the average final cumulative regret of **Thompson Sampling (Beta)**?", lo=2, hi=80, step=1, start=30, tol=10, unit="regret"),
    ],
    knobs=[dict(id="gap", label="Gap Δ (best − runner-up)", options=[0.04, 0.08, 0.15], default=0.08)],
    goal="Both UCB1 and Thompson Sampling beat ε-greedy cumulative regret at T = 2000, with Thompson Sampling achieving the lowest regret.",
    debrief="""
**1. Constant `ε` pays a permanent linear tax.** Even once `ε`-greedy knows arm 5 wins, it keeps throwing away 20% of traffic on random arms—producing a straight line whose slope never bends.

**2. UCB1 and Thompson Sampling bend into `O(log T)` curves.** Both concentrate exploration on arms that could still plausibly beat the leader. Notice that in the experiment we pass `c = 0.6` (calibrated to Bernoulli rewards with `σ ≤ 0.5`) rather than the loose worst-case `c = √2 ≈ 1.414`, which explores ~5× more conservatively.

**3. Why Thompson Sampling wins in practice.** UCB1 treats every arm as having the worst-case variance `0.25` and ignores the shape of the Beta posterior. Thompson Sampling adapts automatically to the actual Bernoulli variance `p_i (1 − p_i)` with zero tuning constant `c`, matching the Lai–Robbins information-theoretic lower bound asymptotically.

**4. Small gaps are harder (`1 / Δ` scaling).** Lower the `gap` knob to `0.04`: separating `0.48` from `0.52` requires ~4× more evidence, so UCB1 and Thompson take longer to flatten—yet both still cleanly outpace constant `ε`-greedy.

**On real data.** With arms set to a real bank's conversion rates by month (7% to 44%), choosing at random would lose about **406** conversions in 1,500 calls. ε-greedy loses **78**, because it never stops exploring; Thompson sampling loses **30** and UCB1 **22**. The rates are real but the replay is simulated: a real month cannot be chosen like an arm, and its rate also reflects who was called.
""",
)
