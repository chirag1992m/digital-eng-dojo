import math
import numpy as np
from cml_lab.real import load_wine
from cml_lab.utils import standardize_apply, standardize_fit


def _make_conditioned_data(scale_ratio=10.0, n=400, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0.0, 1.0, size=(n, 4))
    Z -= Z.mean(axis=0)
    u, _, _ = np.linalg.svd(Z, full_matrices=False)
    Q = u * math.sqrt(n)
    cov = np.eye(4, dtype=np.float64)
    cov[0, 1] = cov[1, 0] = 0.5
    Z_corr = Q @ np.linalg.cholesky(cov).T
    scales = np.array([1.0, 1.0, math.sqrt(float(scale_ratio)), float(scale_ratio)], dtype=np.float64)
    X = Z_corr * scales
    w_true = np.array([2.0, -2.0, 1.5, 0.5], dtype=np.float64)
    b_true = 2.0
    y = X @ w_true + b_true + rng.normal(0.0, 0.5, size=n)
    return X, y


def _safe_lr(X):
    n = len(X)
    X_aug = np.column_stack([X, np.ones(n, dtype=np.float64)])
    s_max = float(np.linalg.svd(X_aug, compute_uv=False)[0])
    l_max = (s_max * s_max) / n
    return 0.9 / max(l_max, 1e-12)


def _run_suite(m, scale_ratio, steps=150):
    X, y = _make_conditioned_data(scale_ratio=scale_ratio)
    w_opt, b_opt = m.ols_svd(X, y)
    opt_loss = float(0.5 * np.mean((X @ w_opt + b_opt - y) ** 2))
    lr_raw = _safe_lr(X)

    _, _, h_gd = m.gd_linear(X, y, lr=lr_raw, steps=steps, momentum=0.0, nesterov=False)
    _, _, h_poly = m.gd_linear(X, y, lr=lr_raw, steps=steps, momentum=0.9, nesterov=False)
    _, _, h_nest = m.gd_linear(X, y, lr=lr_raw, steps=steps, momentum=0.9, nesterov=True)

    mean, std = standardize_fit(X)
    Xs = standardize_apply(X, mean, std)
    lr_std = _safe_lr(Xs)
    _, _, h_std = m.gd_linear(Xs, y, lr=lr_std, steps=steps, momentum=0.0, nesterov=False)
    _, _, h_std_nest = m.gd_linear(Xs, y, lr=lr_std, steps=steps, momentum=0.9, nesterov=True)

    # Convert 0.5*MSE loss gaps to full MSE gaps
    gaps = {
        "Vanilla GD (unscaled)": [max(1e-12, 2.0 * (v - opt_loss)) for v in h_gd],
        "Polyak β=0.9 (unscaled)": [max(1e-12, 2.0 * (v - opt_loss)) for v in h_poly],
        "Nesterov β=0.9 (unscaled)": [max(1e-12, 2.0 * (v - opt_loss)) for v in h_nest],
        "Vanilla GD (standardized)": [max(1e-12, 2.0 * (v - opt_loss)) for v in h_std],
        "Nesterov β=0.9 (standardized)": [max(1e-12, 2.0 * (v - opt_loss)) for v in h_std_nest],
    }
    std_steps = next((i + 1 for i, g in enumerate(gaps["Vanilla GD (standardized)"]) if g < 0.01), steps)
    return {
        "kappa_raw": float(m.condition_number(X)),
        "kappa_std": float(m.condition_number(Xs)),
        "gaps": gaps,
        "std_steps": int(std_steps),
    }


def run(m, lab, scale_ratio=10.0):
    steps = 150
    lab.status(f"Running GD, Polyak, and Nesterov at scale_ratio = {scale_ratio}", 0.25)
    res = _run_suite(m, scale_ratio=scale_ratio, steps=steps)

    lab.chart(
        "conv_raw",
        f"MSE gap to exact OLS optimum over {steps} steps (scale_ratio = {scale_ratio:g})",
        "iteration",
        "MSE − MSE(OLS)",
        logy=True,
    )
    sample_steps = list(range(1, 21)) + list(range(25, steps + 1, 5))
    for name in (
        "Vanilla GD (unscaled)",
        "Polyak β=0.9 (unscaled)",
        "Nesterov β=0.9 (unscaled)",
        "Vanilla GD (standardized)",
    ):
        curve = res["gaps"][name]
        for s in sample_steps:
            lab.point("conv_raw", name, s, curve[s - 1])

    lab.status("Comparing final MSE gap across conditioning regimes", 0.70)
    lab.chart(
        "scale_bar",
        "Final MSE gap at step 150 across feature scale ratios",
        "scale_ratio",
        "MSE gap at step 150",
        kind="bar",
        logy=True,
    )
    bench = res if abs(scale_ratio - 10.0) < 1e-9 else _run_suite(m, scale_ratio=10.0, steps=steps)
    for sr in (1.0, 10.0, 25.0):
        r_sr = res if abs(sr - scale_ratio) < 1e-9 else (bench if abs(sr - 10.0) < 1e-9 else _run_suite(m, scale_ratio=sr, steps=steps))
        label = f"ratio = {sr:g} (κ²={r_sr['kappa_raw']**2:.0f})"
        lab.bar("scale_bar", label, r_sr["gaps"]["Vanilla GD (unscaled)"][-1], "Vanilla GD (raw)")
        lab.bar("scale_bar", label, r_sr["gaps"]["Polyak β=0.9 (unscaled)"][-1], "Polyak (raw)")
        lab.bar("scale_bar", label, r_sr["gaps"]["Nesterov β=0.9 (unscaled)"][-1], "Nesterov (raw)")
        lab.bar("scale_bar", label, r_sr["gaps"]["Vanilla GD (standardized)"][-1], "Vanilla GD (std)")

    gd_gap = res["gaps"]["Vanilla GD (unscaled)"][-1]
    poly_gap = res["gaps"]["Polyak β=0.9 (unscaled)"][-1]
    nest_gap = res["gaps"]["Nesterov β=0.9 (unscaled)"][-1]

    lab.metric("Feature κ(Xc) / Hessian κ²", res["kappa_raw"] ** 2, "", f"κ(Xc) = {res['kappa_raw']:.2f} → std κ(Xc) = {res['kappa_std']:.2f}")
    lab.metric("Vanilla GD MSE gap (raw)", gd_gap, "", "at step 150")
    lab.metric("Polyak β=0.9 MSE gap (raw)", poly_gap, "", f"{gd_gap / max(poly_gap, 1e-12):.0f}× smaller than vanilla")
    lab.metric("Nesterov β=0.9 MSE gap (raw)", nest_gap, "", f"{gd_gap / max(nest_gap, 1e-12):.0f}× smaller than vanilla")
    lab.metric("Standardized GD steps < 0.01", res["std_steps"], "steps", f"vs raw step-150 gap {gd_gap:.3f}")

    _real_data(m, lab)
    lab.answer("gd_gap", gd_gap)
    lab.answer("std_steps", float(res["std_steps"]))

    b_gd = bench["gaps"]["Vanilla GD (unscaled)"][-1]
    b_poly = bench["gaps"]["Polyak β=0.9 (unscaled)"][-1]
    b_nest = bench["gaps"]["Nesterov β=0.9 (unscaled)"][-1]
    ok = (
        b_gd > 0.5
        and b_gd / max(b_poly, 1e-12) > 100.0
        and b_gd / max(b_nest, 1e-12) > 100.0
        and bench["std_steps"] < 20
    )
    lab.goal(
        ok,
        f"At scale_ratio=10: vanilla gap={b_gd:.3f}, Polyak={b_poly:.2e}, Nesterov={b_nest:.2e}, standardized GD hits <0.01 in {bench['std_steps']} steps.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, q, _ = load_wine(color="red")
    y = q - np.mean(q)
    Xc = X - X.mean(axis=0)
    Xs = Xc / X.std(axis=0)
    w_opt = m.ols_svd(Xs, y)[0]
    best = float(np.mean((Xs @ w_opt - y) ** 2))
    lab.chart("real_wine", "Real data: predicting red wine quality (1599 wines, 11 lab measurements)", "GD step", "loss above OLS optimum", logx=True, logy=True)
    k_raw, k_std = m.condition_number(Xc), m.condition_number(Xs)
    for name, A in ((f"raw units (κ = {k_raw:,.0f})", Xc), (f"standardized (κ = {k_std:.1f})", Xs)):
        w = np.zeros(A.shape[1])
        lr = 1.0 / np.linalg.norm(A, 2) ** 2 * len(A)
        for t in range(1, 1001):
            w -= lr * A.T @ (A @ w - y) / len(A)
            if t in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000):
                lab.point("real_wine", name, t, max(float(np.mean((A @ w - y) ** 2)) - best, 1e-12))
    lab.metric("Wine: condition number", k_raw, "", f"{k_std:.1f} after standardizing")
