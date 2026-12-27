import numpy as np
from stat_lab.datasets import make_eight_schools


def _eval_clinics(m, tau_true, n_trials=35, j_clinics=16, seed=7):
    rng = np.random.default_rng(seed)
    tau_grid = np.linspace(0.0, 35.0, 71)
    mse_no, mse_comp, mse_hier = [], [], []
    for _ in range(n_trials):
        sigma = rng.uniform(4.0, 14.0, size=j_clinics)
        theta_true = rng.normal(10.0, tau_true, size=j_clinics)
        y = rng.normal(theta_true, sigma)
        mu_pool, _ = m.complete_pooling(y, sigma)
        _, _, theta_hier, _ = m.hierarchical_eight_schools(y, sigma, tau_grid)
        mse_no.append(float(np.mean((y - theta_true) ** 2)))
        mse_comp.append(float(np.mean((mu_pool - theta_true) ** 2)))
        mse_hier.append(float(np.mean((theta_hier - theta_true) ** 2)))
    return float(np.mean(mse_no)), float(np.mean(mse_comp)), float(np.mean(mse_hier))


def run(m, lab, tau_true=6.0):
    names, y, sigma = make_eight_schools()
    tau_grid = np.linspace(0.0, 30.0, 301)

    lab.status("Running exact hierarchical grid integration on the Eight Schools", 0.15)
    mu_pool, se_pool = m.complete_pooling(y, sigma)
    w_tau, mu_post, theta_post, theta_sd = m.hierarchical_eight_schools(y, sigma, tau_grid)
    tau_mean = float(np.sum(w_tau * tau_grid))

    # Chart 1: Eight Schools comparison bar chart
    lab.chart("schools", "Eight Schools: No Pooling vs Hierarchical Partial Pooling vs Complete Pooling",
              "school", "estimated SAT coaching effect (pts)", kind="bar",
              ref={"y": mu_pool, "label": "complete pooling"})
    for j, name in enumerate(names):
        lab.bar("schools", name, float(y[j]), "No pooling (raw y)")
        lab.bar("schools", name, float(theta_post[j]), "Hierarchical (partial pooling)")
        lab.bar("schools", name, float(mu_pool), "Complete pooling")

    # Chart 2: Iconic BDA3 Fig 5.6 shrinkage paths E[theta_j | y, tau] vs tau
    lab.chart("shrink", "Conditional school estimates E[θ_j | y, τ] as heterogeneity τ grows",
              "between-school SD τ", "posterior mean E[θ_j | y, τ]")
    show_idx = [0, 6, 3, 4, 2]  # A (+28), G (+18), D (+7), E (-1), C (-3)
    for t in np.linspace(0.0, 30.0, 31):
        _, _, th_t, _ = m.partial_pooling_given_tau(y, sigma, float(t))
        for j in show_idx:
            lab.point("shrink", f"{names[j]} (y={y[j]:+.0f}, σ={sigma[j]:.0f})", float(t), float(th_t[j]))

    # Chart 3: Synthetic multi-clinic MSE across true heterogeneity levels
    lab.chart("mse", "16-clinic simulation: out-of-sample MSE to true θ_j across τ_true",
              "true heterogeneity", "mean squared error (lower is better)", kind="bar")
    sim_res = {}
    for idx, tv in enumerate([2.0, 6.0, 18.0]):
        lab.status(f"Simulating 16 clinics across 35 trials at τ_true = {tv}", 0.40 + 0.18 * idx)
        m_no, m_comp, m_hier = _eval_clinics(m, tv, n_trials=35, j_clinics=16, seed=7 + idx)
        sim_res[tv] = (m_no, m_comp, m_hier)
        lbl = f"τ_true = {tv:.0f}"
        lab.bar("mse", lbl, m_no, "No pooling")
        lab.bar("mse", lbl, m_comp, "Complete pooling")
        lab.bar("mse", lbl, m_hier, "Hierarchical (partial)")

    sel_no, sel_comp, sel_hier = sim_res[tau_true]
    ref_no, ref_comp, ref_hier = sim_res[6.0]
    mse_red_6 = 100.0 * (1.0 - ref_hier / ref_no)
    mse_red_sel = 100.0 * (1.0 - sel_hier / sel_no)

    lab.metric("School A raw → shrunk", float(theta_post[0]), "pts", f"from +28.0 ± 15.0 (post SD {theta_sd[0]:.1f})")
    lab.metric("Eight Schools E[τ | y]", tau_mean, "pts", f"global μ = {mu_post:.2f} (pooled {mu_pool:.2f} ± {se_pool:.2f})")
    lab.metric(f"Hierarchical MSE (τ={tau_true:.0f})", sel_hier, "", f"{mse_red_sel:.1f}% lower than No Pooling ({sel_no:.1f})")
    lab.metric(f"Complete pooling MSE (τ={tau_true:.0f})", sel_comp, "", "collapses when τ_true is large")

    lab.answer("school_a", float(theta_post[0]))
    lab.answer("mse_reduction", mse_red_6)

    ok = (theta_post[0] < 14.0
          and ref_hier < ref_no
          and ref_hier < ref_comp)
    lab.goal(ok,
             f"School A shrunk +28 → {theta_post[0]:.1f}; at τ_true=6.0 hierarchical MSE ({ref_hier:.1f}) beats both no pooling ({ref_no:.1f}) and complete pooling ({ref_comp:.1f}).")
