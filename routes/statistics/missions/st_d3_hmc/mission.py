META = dict(
    act=4, n=3, year=1987,
    title="Glide with Hamiltonian dynamics",
    tag="Hamiltonian Monte Carlo & leapfrog",
    minutes=18, concepts=["hmc"], models="",
    brief="""
Random-walk Metropolis-Hastings explores correlated or high-dimensional posteriors like a drunkard taking tiny blind steps: diffusing distance `L` costs `O(L²)` steps. **Hamiltonian Monte Carlo (HMC)** replaces blind proposals with physics.

Treat `-log p(q)` as potential energy, sample random momentum `p ~ N(0, I)`, and integrate Hamilton's equations with the symplectic **leapfrog** integrator. Because leapfrog preserves phase-space volume and is time-reversible, a single Metropolis check on the total energy drift `H_cur - H_prop` makes the chain exact—even after gliding far across curved ridges.

Build `leapfrog`, `hamiltonian`, and `hmc_sample`, then race HMC against tuned Random-Walk MH at an identical density/gradient evaluation budget on both a strongly correlated Gaussian (`ρ = 0.96`) and a curved banana posterior.
""",
    refs=[],
    reads=[
        dict(t="Michael Betancourt, A Conceptual Introduction to Hamiltonian Monte Carlo (2017)", u="https://arxiv.org/abs/1701.02434"),
        dict(t="Radford Neal (2011), MCMC Using Hamiltonian Dynamics", u="https://arxiv.org/abs/1206.1901"),
        dict(t="Chi Feng, The Markov-Chain Monte Carlo Interactive Gallery", u="https://chi-feng.github.io/mcmc-demo/"),
    ],
    hints=[
        "In `leapfrog`, remember `U(q) = -log p(q)`, so force `-∇U(q) = +∇log p(q)`. Start with a half-step in momentum `p += 0.5 * eps * grad_log_prob(q)`, alternate `n_steps` full position steps `q += eps * p` with `n_steps - 1` full momentum steps `p += eps * grad_log_prob(q)`, and finish with a final half-step in momentum.",
        "In `hamiltonian`, return `-log_prob(q) + 0.5 * np.dot(p, p)`. Lower Hamiltonian means higher joint probability `exp(-H)`.",
        "In `hmc_sample`, resample `p ~ N(0, I)` each iteration, compute `H_cur`, run `leapfrog` (negating `p_prop` for formal reversibility), compute `H_prop`, and accept with log-probability `H_cur - H_prop` (rejecting non-finite proposals).",
    ],
    predict=[
        dict(id="hmc_ratio", q="On a strongly correlated 2D Gaussian (`ρ = 0.96`) with an identical budget of **12,000** log-density/gradient evaluations, how many **times higher** is HMC's Effective Sample Size (`n_leapfrog = 12`) than tuned Random-Walk MH?", lo=1.0, hi=30.0, step=0.5, start=4.0, tol=5.0, unit="×"),
        dict(id="hmc_acc", q="Unlike Random-Walk MH (optimal around ~23–40% acceptance), HMC stays near a constant-energy contour. What is HMC's **acceptance rate** at `eps = 0.28`, `n_leapfrog = 12`?", lo=20, hi=100, step=1, start=60, tol=15, unit="%"),
    ],
    knobs=[dict(id="n_leapfrog", label="Leapfrog steps per trajectory (L)", options=[3, 12, 25], default=12)],
    goal="HMC achieves at least 5× higher ESS per evaluation than tuned Random-Walk MH on the ρ = 0.96 Gaussian with > 70% acceptance.",
    debrief="""
**1. Ballistic motion beats random diffusion.** Along a narrow ridge (`ρ = 0.96`), isotropic random-walk MH is bottlenecked by the narrow width (`σ_min = 0.2`) and needs hundreds of tiny steps to cross the long axis (`σ_max = 1.4`). HMC uses the gradient to bounce smoothly off the valley walls and glides from one end to the other in a single trajectory—delivering **10×+ more effective samples per evaluation** even after paying for 12 gradient calls per draw.

**2. Why leapfrog instead of Euler?** Explicit Euler spirals outward in phase space, blowing up energy `H` and breaking volume preservation (`det J ≠ 1`). Leapfrog's half-full-half kick-drift-kick is **symplectic** and **time-reversible**: energy oscillates gently instead of drifting, so acceptance stays near 90%+ even over long trajectories.

**3. Trajectory length `L` matters.** Try the knob: `L = 3` is too short and reverts toward diffusive random-walk behavior. Very large `L` wastes gradient evaluations (and can U-turn right back toward where the trajectory began)—which is precisely why modern probabilistic programming languages like Stan and NumPyro use **NUTS** (the No-U-Turn Sampler) to choose `L` automatically.

**On real data.** On a real 9-parameter posterior (mortality in 299 heart-failure patients), one leapfrog step behaves like a random walk, with lag-1 autocorrelation **0.82**. At `L = 4` it drops to about **−0.1**, and longer trajectories overshoot to the far side and turn negative (**−0.31** at `L = 16`, with 94% still accepted). More steps cost more gradients, so four is a good deal here.
""")
