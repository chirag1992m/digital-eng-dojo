import math
import numpy as np
from stat_lab.real import load_quakes, load_wine


def run(m, lab, eps=0.1):
    rng = np.random.default_rng(2025)
    ns = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    trials = 2500

    # Pareto Type I (alpha=2.2): X = 1 + pareto(alpha) has finite mean & variance, infinite 3rd moment
    alpha = 2.2
    mu_par = alpha / (alpha - 1.0)
    sd_par = math.sqrt(alpha / (((alpha - 1.0) ** 2) * (alpha - 2.0)))

    lab.status("Measuring CLT convergence speed across 4 distributions", 0.2)
    lab.chart(
        "ks_conv",
        "KS distance of standardized sample means from N(0, 1)",
        "sample size n",
        "KS distance to N(0, 1)",
        logx=True,
    )

    ks_table = {k: {} for k in ("Uniform(0,1)", "Exponential(1)", "Pareto(alpha=2.2)", "Cauchy(0,1)")}
    for n in ns:
        u = rng.uniform(0.0, 1.0, size=(trials, n))
        e = rng.exponential(1.0, size=(trials, n))
        p = 1.0 + rng.pareto(alpha, size=(trials, n))
        c = rng.standard_cauchy(size=(trials, n))

        zu = m.clt_z_scores(u, 0.5, 1.0 / math.sqrt(12.0))
        ze = m.clt_z_scores(e, 1.0, 1.0)
        zp = m.clt_z_scores(p, mu_par, sd_par)
        zc = m.clt_z_scores(c, 0.0, 1.0)

        for name, z in (
            ("Uniform(0,1)", zu),
            ("Exponential(1)", ze),
            ("Pareto(alpha=2.2)", zp),
            ("Cauchy(0,1)", zc),
        ):
            d = float(m.ks_distance_to_normal(z))
            ks_table[name][n] = d
            lab.point("ks_conv", name, n, d)

    lab.status("Comparing empirical tail probability vs Markov, Chebyshev & Hoeffding", 0.7)
    lab.chart(
        "bounds",
        f"Tail probability P(|p̂ − 0.5| ≥ {eps}) for Bernoulli(0.5)",
        "sample size n",
        "probability",
        logy=True,
    )
    tail_ns = [10, 25, 50, 100, 150, 200, 300, 400]
    rng_b = np.random.default_rng(7)
    emp_at_200 = 0.0
    all_valid = True
    for n in tail_ns:
        phat = rng_b.binomial(n, 0.5, size=20000) / n
        emp = float(np.mean(np.abs(phat - 0.5) >= eps))
        # Upper-tail Markov: P(Xbar >= 0.5 + eps) <= 0.5 / (0.5 + eps)
        mk = min(1.0, 0.5 / (0.5 + eps))
        ch = float(m.chebyshev_bound(n, eps, var=0.25))
        hf = float(m.hoeffding_bound(n, eps, a=0.0, b=1.0))
        lab.point("bounds", "Markov (one-sided)", n, max(mk, 1e-5))
        lab.point("bounds", "Chebyshev (1/n)", n, max(ch, 1e-5))
        lab.point("bounds", "Hoeffding (exp)", n, max(hf, 1e-5))
        lab.point("bounds", "Empirical (20k trials)", n, max(emp, 1e-5))
        if n == 200:
            emp_at_200 = emp
        if emp > hf + 0.01 or emp > ch + 0.01:
            all_valid = False

    pareto_128 = ks_table["Pareto(alpha=2.2)"][128]
    hoeff_200_pct = 100.0 * float(m.hoeffding_bound(200, eps, a=0.0, b=1.0))
    cheb_200_pct = 100.0 * float(m.chebyshev_bound(200, eps, var=0.25))

    lab.metric("Uniform KS (n=256)", ks_table["Uniform(0,1)"][256], "KS")
    lab.metric("Pareto(2.2) KS (n=128)", pareto_128, "KS", f"still {ks_table['Pareto(alpha=2.2)'][256]:.3f} at n=256")
    lab.metric("Cauchy KS (n=256)", ks_table["Cauchy(0,1)"][256], "KS", "never converges")
    lab.metric(f"Hoeffding bound (n=200, eps={eps})", hoeff_200_pct, "%", f"Chebyshev {cheb_200_pct:.1f}%, empirical {100 * emp_at_200:.2f}%")

    _real_data(m, lab)
    lab.answer("pareto_ks", pareto_128)
    lab.answer("hoeffding_200", hoeff_200_pct)

    hf_400 = float(m.hoeffding_bound(400, 0.1, a=0.0, b=1.0))
    ch_400 = float(m.chebyshev_bound(400, 0.1, var=0.25))
    ok = (
        ks_table["Uniform(0,1)"][256] < 0.05
        and ks_table["Exponential(1)"][256] < 0.05
        and ks_table["Cauchy(0,1)"][256] > 0.30
        and hf_400 < ch_400 * 0.05
        and all_valid
    )
    lab.goal(
        ok,
        f"Uniform {ks_table['Uniform(0,1)'][256]:.3f}, Exp {ks_table['Exponential(1)'][256]:.3f} (<0.05); Cauchy {ks_table['Cauchy(0,1)'][256]:.3f} (>0.30); Hoeffding beats Chebyshev by {ch_400 / max(hf_400, 1e-12):.0f}x at n=400.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    _, mag = load_quakes()
    alcohol = load_wine()[0]["alcohol"]
    rng = np.random.default_rng(0)
    lab.chart("real_clt", "Real data: how far are sample means from normal?", "sample size n", "KS distance to N(0, 1)", logx=True, logy=True)
    out = {}
    for name, pop in (("wine alcohol content", alcohol), ("earthquake energy", 10.0 ** (1.5 * (mag - 7.0)))):
        for n in (5, 20, 80, 320, 1280):
            z = m.clt_z_scores(rng.choice(pop, size=(2000, n)), float(np.mean(pop)), float(np.std(pop)))
            out[name, n] = m.ks_distance_to_normal(z)
            lab.point("real_clt", name, n, out[name, n])
    lab.metric("KS distance at n = 1280: earthquakes", out["earthquake energy", 1280], "", f"wine alcohol {out['wine alcohol content', 1280]:.3f} (already {out['wine alcohol content', 5]:.3f} at n = 5)")
