META = dict(
    act=6, n=1, year=1906, title="Stationary states & mixing times",
    tag="Markov chains, spectral gap & hitting times",
    minutes=20, concepts=["markov"],
    models="PageRank, MCMC samplers, queueing networks, and Hidden Markov Models",
    brief="""
A finite Markov chain moves from state `i` to state `j` with probability `P[i, j]`. Even when every step is random, an irreducible aperiodic chain forgets where it started and settles into a unique **stationary distribution** `π` satisfying `π P = π`.

How fast it forgets is governed by the **spectral gap** `1 − |λ₂|`, where `λ₂` is the second-largest eigenvalue of `P` in magnitude. When two dense clusters are connected by a narrow bridge of probability `bridge_p`, `|λ₂|` creeps toward `1`, total variation distance `TV(t) = ½ ‖p_t − π‖₁` decays slowly like `|λ₂|ᵗ`, and the chain gets trapped inside one cluster for dozens or hundreds of steps.

Implement four core Markov chain primitives in pure NumPy:
- `stationary_distribution(P, tol=1e-12, max_iter=10000)` — find the invariant row vector `π` summing to `1` such that `π P = π`.
- `total_variation(p, q)` — total variation distance `½ ∑ |p_i − q_i|`.
- `spectral_gap(P)` — `1 − |λ₂|` using the eigenvalues of `P`.
- `expected_hitting_times(P, target_states)` — solve `(I − Q) h = 1` for the expected steps from every state to first reach `target_states`.
""",
    refs=[],
    reads=[
        dict(t="Blitzstein & Hwang — Introduction to Probability (Ch. 11: Markov Chains)", u="https://projects.iq.harvard.edu/stat110/home"),
        dict(t="Levin, Peres & Wilmer — Markov Chains and Mixing Times", u="https://pages.uoregon.edu/dlevin/MARKOV/"),
        dict(t="Victor Powell — Markov Chains Explained Visually", u="https://setosa.io/ev/markov-chains/"),
    ],
    hints=[
        "To handle even periodic chains safely in power iteration, iterate on the lazy chain `P_lazy = 0.5 * (np.eye(n) + P)` (it has the exact same stationary distribution as `P`), or solve the linear system `(P.T - I) π = 0` with the constraint `∑ π_i = 1`.",
        "For `spectral_gap(P)`, compute `mags = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]`. The largest modulus is `1.0` (Perron–Frobenius); return `float(1.0 - mags[1])`.",
        "For `expected_hitting_times(P, target_states)`, let `T` be the indices not in `target_states`, extract the submatrix `Q = P[np.ix_(T, T)]`, and solve `(np.eye(len(T)) - Q) h_T = np.ones(len(T))`. Target states have hitting time `0.0`.",
    ],
    predict=[
        dict(id="gap_bottle", q="Both chains have 6 states arranged as two triangles. The well-connected prism has spectral gap 0.50. With a single weak bridge `bridge_p = 0.05`, what is the **spectral gap** `1 − |λ₂|` of the bottlenecked chain?", lo=0.0, hi=0.40, step=0.005, start=0.15, tol=0.06, unit=""),
        dict(id="t_mix_bottle", q="Starting at state 0, the well-connected chain reaches `TV ≤ 0.05` in 4 steps. How many steps does the **bottlenecked chain** (`bridge_p = 0.05`) take to reach `TV ≤ 0.05`?", lo=5, hi=200, step=1, start=40, tol=35, unit="steps"),
    ],
    knobs=[dict(id="bridge_p", label="Bridge probability between clusters", options=[0.01, 0.05, 0.25], default=0.05)],
    goal="The bottlenecked chain has spectral gap < 0.15 and takes more than 5× as many steps to mix below TV = 0.05 as the well-connected chain.",
    debrief="""
Both networks are doubly stochastic with the exact same uniform stationary distribution `π = (1/6, …, 1/6)`—yet their dynamics could hardly be more different.

**1. Mixing is governed by `|λ₂|ᵗ`.** On a log-TV plot, both curves straighten into lines whose slopes are `log |λ₂|`. Cutting three bridges of weight 0.25 down to one bridge of weight `0.05` collapses the spectral gap from `0.50` to `~0.031`, inflating mixing time by nearly **20×**.

**2. Metastability traps both Markov chains and MCMC samplers.** Starting in cluster A, the chain rapidly equilibrates *within* A (fast eigenvalues) and then lingers there for dozens of steps waiting to cross the bottleneck. This is the exact geometric reason multimodal posteriors defeat random-walk Metropolis-Hastings.

**3. Hitting times scale inversely with the bottleneck.** Try lowering `bridge_p` to `0.01`: the spectral gap drops to `~0.0066`, the mixing time rockets past 300 steps, and expected hitting time across the bridge explodes in proportion to `1 / bridge_p`.

**On real data.** A 3-state chain fitted to Washington DC's hourly weather in 2011 predicts **65.3%** clear hours in the long run; 2012 had **66.0%**. The spectral gap is **0.22**, so starting from rain, the forecast is almost the long-run average after a day: in this model, today's weather says little about the day after tomorrow. From a clear hour, the expected wait for rain or snow is **37 hours**.
""",
)
