import math
import numpy as np
from stat_lab.real import load_mushrooms
from stat_lab.math_utils import norm_pdf, rankdata


def _gaussian_pmf(x, mu, sigma):
    q = norm_pdf(x, mu, sigma)
    q = np.maximum(q, 1e-300)
    return q / np.sum(q)


def _fit_kl(m, x, p, direction, mu_lo, mu_hi, sd_lo, sd_hi):
    best_val, best_mu, best_sd = float("inf"), 0.0, 1.0
    for mu in np.linspace(mu_lo, mu_hi, 31):
        for sd in np.linspace(sd_lo, sd_hi, 25):
            q = _gaussian_pmf(x, mu, sd)
            val = m.kl_divergence(p, q) if direction == "forward" else m.kl_divergence(q, p)
            if val < best_val:
                best_val, best_mu, best_sd = val, float(mu), float(sd)
    # Local refinement around coarse optimum
    mu_step = (mu_hi - mu_lo) / 30.0
    sd_step = (sd_hi - sd_lo) / 24.0
    for mu in np.linspace(max(mu_lo, best_mu - mu_step), min(mu_hi, best_mu + mu_step), 19):
        for sd in np.linspace(max(0.15, best_sd - sd_step), best_sd + sd_step, 19):
            q = _gaussian_pmf(x, mu, sd)
            val = m.kl_divergence(p, q) if direction == "forward" else m.kl_divergence(q, p)
            if val < best_val:
                best_val, best_mu, best_sd = val, float(mu), float(sd)
    return best_mu, best_sd, best_val


def _quantile_joint(x, y, bins=16):
    n = len(x)
    bx = np.minimum(bins - 1, ((rankdata(x) - 1.0) * bins / n).astype(np.int64))
    by = np.minimum(bins - 1, ((rankdata(y) - 1.0) * bins / n).astype(np.int64))
    counts = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(counts, (bx, by), 1.0)
    return counts / n


def _pearson(x, y):
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    return float(np.sum(dx * dy) / math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy))))


def run(m, lab, sep=3.5):
    lab.status("Fitting forward KL(P||Q) vs reverse KL(Q||P) to bimodal mixture", 0.2)
    x = np.linspace(-6.0, 6.0, 401)
    dx = float(x[1] - x[0])
    mode = 0.5 * sep
    sd_comp = 0.35
    p_raw = 0.5 * norm_pdf(x, -mode, sd_comp) + 0.5 * norm_pdf(x, mode, sd_comp)
    p = p_raw / np.sum(p_raw)

    mu_fwd, sd_fwd, kl_fwd = _fit_kl(m, x, p, "forward", -0.4, 0.4, 0.4, mode + 1.2)
    mu_rev, sd_rev, kl_rev = _fit_kl(m, x, p, "reverse", 0.0, mode + 0.5, 0.2, mode + 1.0)
    q_fwd = _gaussian_pmf(x, mu_fwd, sd_fwd)
    q_rev = _gaussian_pmf(x, mu_rev, sd_rev)

    lab.chart(
        "kl_fit",
        f"Single Gaussian fit to bimodal mixture (peaks at ±{mode:.2f})",
        "x",
        "density",
    )
    for xi, pi, qfi, qri in zip(x[::2], p[::2], q_fwd[::2], q_rev[::2]):
        lab.point("kl_fit", "True bimodal P(x)", float(xi), float(pi / dx))
        lab.point("kl_fit", f"Forward KL: mode-covering (μ={mu_fwd:.2f}, σ={sd_fwd:.2f})", float(xi), float(qfi / dx))
        lab.point("kl_fit", f"Reverse KL: mode-seeking (μ={mu_rev:.2f}, σ={sd_rev:.2f})", float(xi), float(qri / dx))

    js_fwd = float(m.js_divergence(p, q_fwd))
    js_rev = float(m.js_divergence(p, q_rev))
    h_p = float(m.entropy(p))
    ce_fwd = float(m.cross_entropy(p, q_fwd))

    lab.status("Comparing mutual information vs Pearson r on linear and U-shaped data", 0.65)
    rng = np.random.default_rng(42)
    n = 6000
    xs = rng.uniform(-2.0, 2.0, size=n)
    y_lin = xs + rng.normal(0.0, 0.35, size=n)
    y_quad = xs * xs + rng.normal(0.0, 0.25, size=n)
    y_ind = rng.normal(0.0, 1.0, size=n)

    cases = [
        ("Linear (Y = X + e)", y_lin),
        ("Quadratic (Y = X^2 + e)", y_quad),
        ("Independent", y_ind),
    ]
    res = {}
    lab.chart(
        "mi_vs_r",
        "Mutual information (bits) vs |Pearson r| across dependence shapes",
        "relationship",
        "score",
        kind="bar",
    )
    for label, ys in cases:
        r_abs = abs(_pearson(xs, ys))
        mi_val = float(m.mutual_information(_quantile_joint(xs, ys, bins=16)))
        res[label] = (r_abs, mi_val)
        lab.bar("mi_vs_r", label, r_abs, "|Pearson r|")
        lab.bar("mi_vs_r", label, mi_val, "Mutual info (bits)")

    lab.chart(
        "quad_scatter",
        "Noisy parabola Y = X^2 + e (200 sample points)",
        "X",
        "Y",
        kind="scatter",
    )
    for xi, yi in zip(xs[:200], y_quad[:200]):
        lab.point("quad_scatter", "Y = X^2 + e", float(xi), float(yi))

    r_quad, mi_quad = res["Quadratic (Y = X^2 + e)"]

    lab.metric("Forward KL fit (μ, σ)", sd_fwd, "σ", f"μ = {mu_fwd:.2f}, KL(P||Q) = {kl_fwd:.3f} bits, JSD = {js_fwd:.3f}")
    lab.metric("Reverse KL fit center |μ|", abs(mu_rev), "", f"σ = {sd_rev:.2f}, KL(Q||P) = {kl_rev:.3f} bits, JSD = {js_rev:.3f}")
    lab.metric("Cross-entropy H(P, Q_fwd)", ce_fwd, "bits", f"H(P) = {h_p:.3f} + KL = {kl_fwd:.3f}")
    lab.metric("Quadratic Y = X^2", mi_quad, "bits MI", f"|Pearson r| = {r_quad:.3f} (linearly blind)")

    _real_data(m, lab)
    lab.answer("rev_kl_mu", abs(mu_rev))
    lab.answer("quad_mi", mi_quad)

    ok = (
        abs(mu_fwd) < 0.25
        and abs(mu_rev) > 0.35 * sep
        and sd_fwd > sd_rev * 1.25
        and mi_quad > 1.0
        and r_quad < 0.06
        and abs((h_p + kl_fwd) - ce_fwd) < 1e-6
    )
    lab.goal(
        ok,
        f"Forward KL μ={mu_fwd:.2f}, σ={sd_fwd:.2f}; Reverse KL μ={mu_rev:.2f}, σ={sd_rev:.2f}; quadratic MI={mi_quad:.2f} bits vs |r|={r_quad:.3f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    M = load_mushrooms()
    y = M["poisonous"]
    h = m.entropy(np.bincount(y) / len(y))
    info = {}
    for name, c in M.items():
        if name != "poisonous":
            joint = np.zeros((2, int(c.max()) + 1))
            np.add.at(joint, (y, c), 1.0 / len(y))
            info[name] = m.mutual_information(joint)
    lab.chart("real_mushrooms", f"Real data: bits each trait reveals about whether a mushroom is poisonous ({h:.3f} bits to learn)", "trait", "mutual information (bits)", kind="bar",
              ref={"y": h, "label": "everything"})
    ranked = sorted(info, key=info.get, reverse=True)
    for name in ranked[:7] + ["cap shape", "veil type"]:
        lab.bar("real_mushrooms", name, info[name], "mutual information")
    lab.metric(f"Mushrooms: bits from {ranked[0]}", info[ranked[0]], "bits", f"out of {h:.3f}; next is {ranked[1]} with {info[ranked[1]]:.2f}")
