META = dict(
    act=1, n=4, year=1948, title="Surprise, bits, and divergence", tag="Entropy, KL, JS & mutual information",
    minutes=15, concepts=["entropy"], models="",
    brief="""
**Information theory** measures surprise, compression cost, and statistical dependence without ever assuming linearity or Gaussianity.

Implement five core discrete information measures (all defaulting to `base=2.0`, i.e., **bits**):

1. `entropy(p, base=2.0)` — Shannon entropy $H(P) = -\\sum_{p_i > 0} p_i \\log_b p_i$, treating $0 \\log 0 = 0$.
2. `cross_entropy(p, q, base=2.0)` — $H(P, Q) = -\\sum_{p_i > 0} p_i \\log_b q_i$ (returns `inf` if $p_i > 0$ where $q_i = 0$).
3. `kl_divergence(p, q, base=2.0)` — relative entropy $D_{\\mathrm{KL}}(P \\| Q) = \\sum_{p_i > 0} p_i \\log_b(p_i / q_i)$ (returns `inf` on support mismatch).
4. `js_divergence(p, q, base=2.0)` — symmetric, finite Jensen–Shannon divergence $\\frac{1}{2} D_{\\mathrm{KL}}(P \\| M) + \\frac{1}{2} D_{\\mathrm{KL}}(Q \\| M)$ where $M = \\frac{1}{2}(P + Q)$.
5. `mutual_information(joint, base=2.0)` — $I(X; Y) = D_{\\mathrm{KL}}(P_{XY} \\| P_X \\otimes P_Y)$ from a 2-D joint probability table.
""",
    refs=[],
    reads=[
        dict(t="Chris Olah — Visual Information Theory", u="https://colah.github.io/posts/2015-09-Visual-Information-Theory/"),
        dict(t="Claude Shannon (1948) — A Mathematical Theory of Communication", u="https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf"),
        dict(t="Cover & Thomas — Elements of Information Theory", u="https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959"),
    ],
    hints=[
        "Mask with `mask = p > 0` before calling `np.log` so `0 * log(0)` never produces `NaN`. Divide natural logs by `math.log(base)` to convert nats to bits.",
        "In `cross_entropy` and `kl_divergence`, check `if np.any(q[mask] <= 0): return float('inf')` before taking `np.log(q[mask])`.",
        "`js_divergence`: let `m = 0.5 * (p + q)` and average `kl_divergence(p, m, base)` and `kl_divergence(q, m, base)`. `mutual_information`: compute marginals `px = joint.sum(axis=1)` and `py = joint.sum(axis=0)`, then `kl_divergence(joint.ravel(), np.outer(px, py).ravel(), base)`.",
    ],
    predict=[
        dict(id="rev_kl_mu", q="We fit a single Gaussian `Q(μ, σ)` to a 50/50 mixture of `N(−1.75, 0.35²)` and `N(+1.75, 0.35²)`. Forward KL puts `μ = 0`. What center `|μ|` minimizes **reverse KL** `KL(Q || P)`?", lo=0.0, hi=2.5, step=0.05, start=0.5, tol=0.4, unit=""),
        dict(id="quad_mi", q="For the noisy parabola `Y = X² + ε` (`X ~ Uniform(−2, 2)`), Pearson correlation is ~0.00. Discretized into 16×16 quantile bins (max MI = 4 bits), how many **bits** of mutual information does `I(X; Y)` detect?", lo=0.0, hi=4.0, step=0.05, start=0.3, tol=0.6, unit="bits"),
    ],
    knobs=[dict(id="sep", label="Bimodal peak separation", options=[2.0, 3.5, 5.0], default=3.5)],
    goal="Forward KL covers both modes (|mu| < 0.2), reverse KL locks onto a single mode (|mu| > 0.35 * sep), and MI detects > 1.0 bit on Y = X^2 where |Pearson r| < 0.05.",
    debrief="""
**KL divergence is not symmetric**, and that asymmetry drives two completely different families of ML algorithms:

- **Forward KL** $D_{\\mathrm{KL}}(P \\| Q)$ pays an infinite penalty anywhere true data $P(x) > 0$ has $Q(x) \\approx 0$. So minimizing forward KL (maximum likelihood!) forces $Q$ to be **mode-covering**: it stretches across both peaks and plants its mean at `x = 0`, right in the low-density valley.
- **Reverse KL** $D_{\\mathrm{KL}}(Q \\| P)$ pays a steep penalty anywhere $Q(x) > 0$ puts mass where $P(x) \\approx 0$. So minimizing reverse KL (mean-field variational inference!) makes $Q$ **mode-seeking**: it locks tightly onto one peak (`μ ≈ +1.75, σ ≈ 0.35`) and ignores the other mode completely.

**Jensen–Shannon divergence** averages both directions toward the midpoint $M = \\frac{1}{2}(P + Q)$, giving a symmetric, bounded distance in `[0, 1]` bits even when distributions have disjoint support.

Finally, on the symmetric parabola `Y = X² + ε`, positive and negative slopes cancel so **Pearson `r ≈ 0`**. Because **mutual information** $I(X; Y) = D_{\\mathrm{KL}}(P_{XY} \\| P_X P_Y)$ checks whether the full joint distribution factorizes, it easily recovers the nonlinear dependence in bits.

**On real data.** Whether one of 8,124 catalogued mushrooms is poisonous is worth **0.999 bits**, almost a fair coin. Smell alone supplies **0.91** of them. The next best trait, spore colour, gives **0.48**; cap shape gives only **0.05**, and veil type gives exactly **0** because every mushroom in the table has the same one. (This describes the dataset. It is not a foraging guide.)
""",
)
