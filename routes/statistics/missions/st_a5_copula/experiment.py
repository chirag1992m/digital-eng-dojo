import math
import numpy as np
from stat_lab.real import load_tumour_size, load_wine
from stat_lab.math_utils import norm_ppf


def _normal_scores(arr, z_grid):
    order = np.argsort(arr, kind="mergesort")
    scores = np.empty(len(arr), dtype=np.float64)
    scores[order] = z_grid
    return scores


def _matched_t_copula(rng, n, df, target_r, pearson_fn, z_grid):
    """Generate bivariate Student-t(df) copula with exact N(0,1) marginals and Pearson r == target_r."""
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    w = rng.chisquare(df, size=n)
    scale = np.sqrt(df / w)
    x_scores = _normal_scores(z1 * scale, z_grid)

    lo, hi = 0.0, 0.99
    best_y = None
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        t2 = (mid * z1 + math.sqrt(1.0 - mid * mid) * z2) * scale
        y_scores = _normal_scores(t2, z_grid)
        r = pearson_fn(x_scores, y_scores)
        best_y = y_scores
        if r < target_r:
            lo = mid
        else:
            hi = mid
    return x_scores, best_y


def run(m, lab, df=3):
    rng = np.random.default_rng(1959)
    n_cop = 25000
    target_r = 0.60
    z_grid = norm_ppf(np.arange(1, n_cop + 1, dtype=np.float64) / (n_cop + 1.0))

    lab.status("Sampling Gaussian vs Student-t copula matched to Pearson r = 0.60", 0.2)
    g1 = rng.standard_normal(n_cop)
    g2 = target_r * g1 + math.sqrt(1.0 - target_r * target_r) * rng.standard_normal(n_cop)
    xg, yg = _normal_scores(g1, z_grid), _normal_scores(g2, z_grid)
    r_gauss = float(m.pearson_r(xg, yg))
    xt, yt = _matched_t_copula(rng, n_cop, df, r_gauss, m.pearson_r, z_grid)
    r_t = float(m.pearson_r(xt, yt))

    lab.chart(
        "tail_curve",
        f"Upper tail dependence P(F_Y(Y) > q | F_X(X) > q) at identical Pearson r = {r_gauss:.2f}",
        "tail quantile q",
        "joint extreme probability (%)",
    )
    qs = [0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]
    g_tail, t_tail = {}, {}
    for q in qs:
        lg = 100.0 * float(m.upper_tail_dependence(xg, yg, q=q))
        lt = 100.0 * float(m.upper_tail_dependence(xt, yt, q=q))
        g_tail[q], t_tail[q] = lg, lt
        lab.point("tail_curve", f"Gaussian copula (r={r_gauss:.2f})", q, lg)
        lab.point("tail_curve", f"Student-t(df={df}) copula (r={r_t:.2f})", q, lt)

    lab.status("Plotting upper-tail scatter (X > 1.28, top 10% shocks)", 0.55)
    lab.chart(
        "tail_scatter",
        "Conditional upper-tail draws (given X in top 10%, N(0,1) marginals)",
        "Asset X (standard normal score)",
        "Asset Y (standard normal score)",
        kind="scatter",
    )
    g_hi = np.flatnonzero(xg > 1.28)[:150]
    t_hi = np.flatnonzero(xt > 1.28)[:150]
    for i in g_hi:
        lab.point("tail_scatter", "Gaussian copula", float(xg[i]), float(yg[i]))
    for i in t_hi:
        lab.point("tail_scatter", f"Student-t(df={df}) copula", float(xt[i]), float(yt[i]))

    lab.status("Testing nonlinearity and outlier sensitivity across correlation metrics", 0.8)
    rng_s = np.random.default_rng(7)
    # 1. Linear bivariate normal (n=400)
    x_lin = rng_s.standard_normal(400)
    y_lin = 0.6 * x_lin + 0.8 * rng_s.standard_normal(400)
    # 2. Strictly monotonic exponential (n=200)
    x_exp = np.linspace(0.0, 2.0, 200)
    y_exp = np.exp(3.0 * x_exp)
    # 3. Single extreme outlier in 200 correlated points (r = 0.85)
    x_out = rng_s.standard_normal(200)
    y_out = 0.85 * x_out + math.sqrt(1.0 - 0.85 * 0.85) * rng_s.standard_normal(200)
    x_out[-1], y_out[-1] = 12.0, -12.0

    lab.chart(
        "corr_compare",
        "Pearson r vs Spearman rho vs Kendall tau across data pathologies",
        "dataset",
        "correlation",
        kind="bar",
    )
    stats = {}
    for label, xk, yk in (
        ("Linear N(0,1), r=0.6", x_lin, y_lin),
        ("Monotonic y = exp(3x)", x_exp, y_exp),
        ("r=0.85 + 1 outlier", x_out, y_out),
    ):
        pr = float(m.pearson_r(xk, yk))
        sr = float(m.spearman_rho(xk, yk))
        kt = float(m.kendall_tau(xk, yk))
        stats[label] = (pr, sr, kt)
        lab.bar("corr_compare", label, pr, "Pearson r")
        lab.bar("corr_compare", label, sr, "Spearman rho")
        lab.bar("corr_compare", label, kt, "Kendall tau-b")

    pr_out, sr_out, kt_out = stats["r=0.85 + 1 outlier"]
    pr_exp, sr_exp, kt_exp = stats["Monotonic y = exp(3x)"]

    lab.metric("Matched Pearson r", r_t, "", f"Gaussian {r_gauss:.3f} vs t(df={df}) {r_t:.3f}")
    lab.metric("99th-pct tail dep (Gaussian)", g_tail[0.99], "%", f"95th-pct: {g_tail[0.95]:.1f}%")
    lab.metric(f"99th-pct tail dep (t, df={df})", t_tail[0.99], "%", f"95th-pct: {t_tail[0.95]:.1f}%")
    lab.metric("Single outlier: Pearson r", pr_out, "", f"Spearman {sr_out:.2f}, Kendall {kt_out:.2f}")

    _real_data(m, lab)
    lab.answer("t_tail_99", t_tail[0.99])
    lab.answer("outlier_pearson", pr_out)

    min_gap = 10.0 if df <= 3 else 3.0
    ok = (
        abs(r_t - r_gauss) < 0.01
        and (t_tail[0.99] - g_tail[0.99]) > min_gap
        and abs(sr_exp - 1.0) < 1e-6
        and abs(kt_exp - 1.0) < 1e-6
        and sr_out > 0.75
        and pr_out < 0.25
    )
    lab.goal(
        ok,
        f"At q=0.99, t(df={df}) tail dep {t_tail[0.99]:.1f}% vs Gaussian {g_tail[0.99]:.1f}%; exp(3x) Spearman={sr_exp:.2f}; 1 outlier drops Pearson to {pr_out:.2f} (Spearman {sr_out:.2f}).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    radius, area = load_tumour_size()
    W, white = load_wine()
    w = {k: v[white == 1][:600] for k, v in W.items()}
    pairs = {
        "tumour radius vs area": (radius, area),
        "wine: free vs total SO2": (w["free sulfur dioxide"], w["total sulfur dioxide"]),
        "wine: sugar vs density": (w["residual sugar"], w["density"]),
    }
    lab.chart("real_pairs", "Real data: three views of dependence", "pair", "coefficient", kind="bar")
    out = {}
    for name, (a, b) in pairs.items():
        out[name] = (m.pearson_r(a, b), m.spearman_rho(a, b), m.kendall_tau(a, b), m.upper_tail_dependence(a, b, q=0.95))
        for label, v in zip(("Pearson", "Spearman", "Kendall", "upper tail (q = 0.95)"), out[name]):
            lab.bar("real_pairs", name, v, label)
    s, d = out["wine: free vs total SO2"], out["wine: sugar vs density"]
    lab.metric("Wine SO2: upper tail dependence", s[3], "", f"Pearson {s[0]:.2f}; sugar and density have Pearson {d[0]:.2f}, tail {d[3]:.2f}")
