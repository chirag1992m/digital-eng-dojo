import numpy as np
from stat_lab.math_utils import norm_pdf


def _true_bimodal(x):
    return 0.5 * norm_pdf(x, -2.5, 0.35) + 0.5 * norm_pdf(x, 2.5, 0.35)


def run(m, lab, kernel="gaussian"):
    rng = np.random.default_rng(1962)
    n = 300
    samples = np.concatenate([rng.normal(-2.5, 0.35, n // 2), rng.normal(2.5, 0.35, n // 2)])
    grid = np.linspace(-4.5, 4.5, 361)
    dx = float(grid[1] - grid[0])
    p_true = _true_bimodal(grid)

    lab.status(f"Evaluating Silverman and LOO-CV bandwidths ({kernel} kernel)", 0.2)
    h_silv = float(m.silverman_bandwidth(samples))
    candidates = np.geomspace(0.08, 1.5, 30)
    h_cv, cv_scores = m.cv_bandwidth(samples, candidates, kernel=kernel)

    p_silv = m.kde_eval(grid, samples, h_silv, kernel=kernel)
    p_cv = m.kde_eval(grid, samples, h_cv, kernel=kernel)

    ise_silv = float(np.sum((p_silv - p_true) ** 2) * dx)
    ise_cv = float(np.sum((p_cv - p_true) ** 2) * dx)

    lab.chart("density", f"Bimodal density recovery ({kernel} kernel, n={n})", "x", "density p(x)")
    lab.chart("ise", f"Integrated Squared Error vs bandwidth ({kernel} kernel)", "bandwidth h", "ISE", logx=True)
    lab.chart("cv", f"LOO-CV mean log-likelihood vs bandwidth ({kernel} kernel)", "bandwidth h", "mean log p_{-i}(x_i)", logx=True)

    # Subsample grid slightly for clean smooth SVG curves
    for i in range(0, len(grid), 2):
        x_val = float(grid[i])
        lab.point("density", "True density", x_val, float(p_true[i]))
        lab.point("density", f"Silverman (h={h_silv:.2f})", x_val, float(p_silv[i]))
        lab.point("density", f"LOO-CV (h={h_cv:.2f})", x_val, float(p_cv[i]))

    lab.status("Sweeping bandwidths for ISE curve", 0.7)
    for h, score in zip(candidates, cv_scores):
        p_h = m.kde_eval(grid, samples, float(h), kernel=kernel)
        ise_h = float(np.sum((p_h - p_true) ** 2) * dx)
        lab.point("ise", "ISE(h)", float(h), ise_h)
        if score > -20.0:
            lab.point("cv", "LOO-CV log-likelihood", float(h), float(score))

    lab.point("ise", "Silverman choice", h_silv, ise_silv)
    lab.point("ise", "LOO-CV choice", h_cv, ise_cv)

    reduction = 100.0 * (1.0 - ise_cv / ise_silv)
    lab.metric("Silverman bandwidth", h_silv, "", f"ISE = {ise_silv:.4f}")
    lab.metric("LOO-CV bandwidth", h_cv, "", f"ISE = {ise_cv:.4f}")
    lab.metric("ISE reduction", reduction, "%", f"{ise_silv / max(ise_cv, 1e-12):.1f}x lower error")

    lab.answer("silv_bw", round(h_silv, 2))
    lab.answer("cv_bw", round(h_cv, 2))
    lab.goal(h_cv < h_silv and reduction >= 40.0, f"LOO-CV (h={h_cv:.2f}) cut ISE by {reduction:.1f}% vs Silverman (h={h_silv:.2f}).")
