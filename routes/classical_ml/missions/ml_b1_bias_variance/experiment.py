import numpy as np
from cml_lab.real import load_digits


def _poly_design(x, deg):
    # Centered on [-1, 1] for numerical stability across degrees 1..11
    u = 2.0 * x - 1.0
    return np.column_stack([u ** k for k in range(deg + 1)])


def _run_double_descent(m, lam_val, widths, n_tr=40, n_te=200, d=6, sigma=0.45, n_trials=24):
    rng_te = np.random.default_rng(101)
    X_te = rng_te.normal(0.0, 1.0, size=(n_te, d))
    w_star = np.array([1.2, -0.9, 0.7, -0.5, 0.4, -0.3], dtype=np.float64)
    y_te_clean = X_te @ w_star + 0.35 * np.sin(X_te[:, 0] * X_te[:, 1])

    res = {}
    max_p = max(widths)
    # Pre-sample trial training sets & nested random ReLU projections for smooth curves
    rng = np.random.default_rng(202)
    trial_data = []
    for _ in range(n_trials):
        X_tr = rng.normal(0.0, 1.0, size=(n_tr, d))
        y_tr_clean = X_tr @ w_star + 0.35 * np.sin(X_tr[:, 0] * X_tr[:, 1])
        y_tr = y_tr_clean + rng.normal(0.0, sigma, size=n_tr)
        W_full = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, max_p))
        b_full = rng.normal(0.0, 0.2, size=(max_p,))
        trial_data.append((X_tr, y_tr, W_full, b_full))

    for p in widths:
        preds = np.empty((n_trials, n_te), dtype=np.float64)
        for t, (X_tr, y_tr, W_full, b_full) in enumerate(trial_data):
            W = W_full[:, :p]
            b = b_full[:p]
            Phi_tr = m.random_relu_features(X_tr, W, b)
            Phi_te = m.random_relu_features(X_te, W, b)
            preds[t] = m.min_norm_ridge(Phi_tr, y_tr, Phi_te, lam=lam_val)
        res[p] = m.bias_variance_decompose(preds, y_te_clean, noise_var=sigma ** 2)
    return res


def run(m, lab, lam=1e-6):
    # --- Part A: Classical Bias-Variance U-curve on noisy sin(2 pi x) ---
    lab.status("Decomposing polynomial Bias² + Variance on noisy sin(2πx)", 0.25)
    n_tr_poly, sigma_poly, n_trials_poly = 24, 0.35, 60
    x_te = np.linspace(0.04, 0.96, 80)
    y_te_clean = np.sin(2.0 * np.pi * x_te)

    rng_poly = np.random.default_rng(7)
    poly_sets = []
    for _ in range(n_trials_poly):
        x_tr = rng_poly.uniform(0.0, 1.0, size=n_tr_poly)
        y_tr = np.sin(2.0 * np.pi * x_tr) + rng_poly.normal(0.0, sigma_poly, size=n_tr_poly)
        poly_sets.append((x_tr, y_tr))

    lab.chart(
        "poly_bv",
        "Classical Bias² + Variance tradeoff on noisy sin(2πx) (n = 24, σ = 0.35)",
        "polynomial degree",
        "mean squared error",
        logy=True,
        ref={"y": sigma_poly ** 2, "label": "irreducible noise σ²"},
    )
    degs = list(range(1, 12))
    poly_mse = {}
    identity_err = 0.0
    for deg in degs:
        X_te_p = _poly_design(x_te, deg)
        preds = np.empty((n_trials_poly, len(x_te)), dtype=np.float64)
        for t, (x_tr, y_tr) in enumerate(poly_sets):
            X_tr_p = _poly_design(x_tr, deg)
            preds[t] = m.min_norm_ridge(X_tr_p, y_tr, X_te_p, lam=1e-10)
        b2, var, tot = m.bias_variance_decompose(preds, y_te_clean, noise_var=sigma_poly ** 2)
        emp = float(np.mean((preds - y_te_clean[None, :]) ** 2)) + sigma_poly ** 2
        identity_err = max(identity_err, abs(tot - emp))
        poly_mse[deg] = (b2, var, tot)
        lab.point("poly_bv", "Total test MSE", deg, tot)
        lab.point("poly_bv", "Bias²", deg, max(b2, 1e-5))
        lab.point("poly_bv", "Variance", deg, max(var, 1e-5))

    best_deg = min(degs, key=lambda d_: poly_mse[d_][2])

    # --- Part B: Double Descent across interpolation threshold p = n = 40 ---
    lab.status("Sweeping random ReLU width p across interpolation threshold p = n = 40", 0.65)
    widths = [4, 8, 12, 16, 20, 28, 34, 38, 40, 42, 46, 56, 72, 96, 128, 160]
    dd_cur = _run_double_descent(m, lam, widths)
    dd_weak = dd_cur if abs(lam - 1e-6) < 1e-12 else _run_double_descent(m, 1e-6, widths)
    dd_strong = dd_cur if abs(lam - 1.0) < 1e-12 else _run_double_descent(m, 1.0, widths)

    lab.chart(
        "double_descent",
        f"Double descent: random ReLU features (n = 40, active λ = {lam:g})",
        "number of random ReLU features p",
        "test MSE (log scale)",
        logy=True,
    )
    for p in widths:
        b2_c, var_c, tot_c = dd_cur[p]
        lab.point("double_descent", f"Total MSE (λ={lam:g})", p, tot_c)
        lab.point("double_descent", f"Bias² (λ={lam:g})", p, max(b2_c, 1e-4))
        lab.point("double_descent", f"Variance (λ={lam:g})", p, max(var_c, 1e-4))
        if abs(lam - 1.0) > 1e-9:
            lab.point("double_descent", "Total MSE (strong λ=1.0)", p, dd_strong[p][2])

    lab.chart(
        "dd_regimes",
        "Test MSE across regimes at λ = 1e-6 vs λ = 1.0",
        "regime",
        "test MSE",
        kind="bar",
    )
    for p_key, label in ((8, "Underfit (p=8)"), (16, "Classical (p=16)"), (40, "Threshold (p=40)"), (160, "Overparam (p=160)")):
        lab.bar("dd_regimes", label, min(dd_weak[p_key][2], 50.0), "λ = 1e-6")
        lab.bar("dd_regimes", label, dd_strong[p_key][2], "λ = 1.0")

    peak_p_weak = max(widths, key=lambda p: dd_weak[p][2])
    peak_mse_weak = dd_weak[peak_p_weak][2]
    overparam_mse_weak = dd_weak[160][2]
    peak_mse_cur = max(dd_cur[p][2] for p in widths)
    overparam_mse_cur = dd_cur[160][2]

    lab.metric("Best polynomial degree", best_deg, "deg", f"MSE = {poly_mse[best_deg][2]:.3f} (σ² = {sigma_poly**2:.3f})")
    lab.metric("Double-descent peak width", peak_p_weak, "features", f"at λ=1e-6 (n = 40)")
    lab.metric(f"MSE at p=40 (λ={lam:g})", dd_cur[40][2], "", f"peak = {peak_mse_cur:.2f}")
    lab.metric(f"MSE at p=160 (λ={lam:g})", overparam_mse_cur, "", f"vs p=40 ratio = {dd_cur[40][2] / max(overparam_mse_cur, 1e-9):.1f}x")

    _real_data(m, lab)
    lab.answer("best_deg", best_deg)
    lab.answer("peak_p", peak_p_weak)

    u_ok = poly_mse[best_deg][2] < poly_mse[1][2] and poly_mse[best_deg][2] < poly_mse[11][2] and (2 <= best_deg <= 5)
    dd_ok = (32 <= peak_p_weak <= 48) and (overparam_mse_weak < 0.2 * peak_mse_weak)
    id_ok = identity_err < 1e-9
    ok = u_ok and dd_ok and id_ok
    lab.goal(
        ok,
        f"Identity err {identity_err:.1e}; best poly deg = {best_deg}; at λ=1e-6 peak at p={peak_p_weak} (MSE {peak_mse_weak:.2f}) descends to {overparam_mse_weak:.2f} at p=160.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, d = load_digits(classes=[3, 5, 8, 9])
    t = np.where(d > 5, 1.0, -1.0)
    n = 100
    lab.chart("real_digits", "Real data: double descent on handwritten digits, {3, 5} vs {8, 9} (100 training images)", "random ReLU features p", "test MSE (median of 15 draws)", logx=True, logy=True)
    out = {}
    for p in (10, 25, 50, 75, 90, 100, 110, 130, 200, 400, 800):
        errs = {1e-6: [], 1.0: []}
        for s in range(15):
            r = np.random.default_rng(s)
            i = r.permutation(len(X))
            W, b = r.normal(size=(64, p)) / 8.0, r.uniform(-1.0, 1.0, size=p)
            A, C = m.random_relu_features(X[i[:n]], W, b), m.random_relu_features(X[i[n:]], W, b)
            for lam in errs:
                errs[lam].append(float(np.mean((m.min_norm_ridge(A, t[i[:n]], C, lam) - t[i[n:]]) ** 2)))
        for lam, v in errs.items():
            out[lam, p] = float(np.median(v))
            lab.point("real_digits", f"λ = {lam:g}", p, out[lam, p])
    lab.metric("Digits: MSE at p = n = 100", out[1e-6, 100], "", f"p = 800 gives {out[1e-6, 800]:.2f}; λ = 1 at p = 100 gives {out[1.0, 100]:.2f}")
