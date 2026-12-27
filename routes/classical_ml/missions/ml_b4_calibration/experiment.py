import numpy as np
from cml_lab.real import load_bankruptcy
from cml_lab.utils import binary_log_loss, roc_auc_exact, sigmoid


def _make_correlated_nb_dataset(n=3500, d=6, seed=42):
    """Binary classification with 6 strongly correlated features that make Naive Bayes overconfident."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    z = rng.normal(np.where(y == 1, 1.0, -1.0), 1.0)
    X = 0.80 * z[:, None] + 0.60 * rng.normal(0.0, 1.0, size=(n, d))
    return X, y


def _fit_gaussian_nb(X, y):
    mu0 = np.mean(X[y == 0], axis=0)
    mu1 = np.mean(X[y == 1], axis=0)
    v0 = np.var(X[y == 0], axis=0) + 1e-6
    v1 = np.var(X[y == 1], axis=0) + 1e-6
    log_prior = float(np.log(np.mean(y == 1) / np.mean(y == 0)))
    return mu0, v0, mu1, v1, log_prior


def _nb_log_odds(X, params):
    mu0, v0, mu1, v1, log_prior = params
    ll1 = -0.5 * np.sum(np.log(2.0 * np.pi * v1) + ((X - mu1) ** 2) / v1, axis=1)
    ll0 = -0.5 * np.sum(np.log(2.0 * np.pi * v0) + ((X - mu0) ** 2) / v0, axis=1)
    return log_prior + (ll1 - ll0)


def _calibrate_and_eval(m, s_cal_pool, y_cal_pool, s_te, y_te, cal_size):
    s_cal = s_cal_pool[:cal_size]
    y_cal = y_cal_pool[:cal_size]

    p_raw = sigmoid(s_te)
    a, b = m.platt_scaling_fit(s_cal, y_cal)
    p_platt = sigmoid(a * s_te + b)

    x_iso, y_iso = m.isotonic_pava(s_cal, y_cal)
    p_iso = np.interp(s_te, x_iso, y_iso)

    out = {}
    for name, p in (("raw", p_raw), ("platt", p_platt), ("iso", p_iso)):
        ece, b_acc, b_conf = m.expected_calibration_error(y_te, p, n_bins=10)
        brier, rel, res, unc = m.brier_decomposition(y_te, p, n_bins=10)
        out[name] = dict(
            ece=ece, bin_acc=b_acc, bin_conf=b_conf,
            brier=brier, rel=rel, res=res, unc=unc,
            auc=roc_auc_exact(y_te, p),
            logloss=binary_log_loss(y_te, p),
        )
    out["platt_params"] = (a, b)
    return out


def run(m, lab, cal_size=400):
    lab.status("Training overconfident Gaussian Naive Bayes on 6 correlated features", 0.25)
    X, y = _make_correlated_nb_dataset(n=3500, d=6, seed=42)
    X_tr, y_tr = X[:1000], y[:1000]
    X_cal_pool, y_cal_pool = X[1000:2500], y[1000:2500]
    X_te, y_te = X[2500:], y[2500:]

    nb_params = _fit_gaussian_nb(X_tr, y_tr)
    s_cal_pool = _nb_log_odds(X_cal_pool, nb_params)
    s_te = _nb_log_odds(X_te, nb_params)

    lab.status(f"Calibrating on held-out split (n_cal = {cal_size}) via Platt & Isotonic PAVA", 0.6)
    cur = _calibrate_and_eval(m, s_cal_pool, y_cal_pool, s_te, y_te, cal_size)
    bench = cur if cal_size == 400 else _calibrate_and_eval(m, s_cal_pool, y_cal_pool, s_te, y_te, 400)

    # Chart 1: Reliability diagram before & after calibration
    lab.chart(
        "reliability",
        f"Reliability diagram before & after calibration (cal_size = {cal_size})",
        "mean predicted probability (confidence)",
        "empirical positive rate (accuracy)",
    )
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        lab.point("reliability", "Perfect calibration", v, v)
    for key, label in (
        ("raw", f"Uncalibrated NB (ECE={cur['raw']['ece']:.3f})"),
        ("platt", f"Platt Scaling (ECE={cur['platt']['ece']:.3f})"),
        ("iso", f"Isotonic PAVA (ECE={cur['iso']['ece']:.3f})"),
    ):
        for conf, acc in zip(cur[key]["bin_conf"], cur[key]["bin_acc"]):
            if np.isfinite(conf) and np.isfinite(acc):
                lab.point("reliability", label, float(conf), float(acc))

    # Chart 2: ECE & Brier Reliability comparison across calibration split sizes
    lab.chart(
        "cal_curve",
        "Test ECE vs calibration set size (Platt vs Isotonic PAVA)",
        "calibration split size",
        "test ECE",
    )
    for sz in (100, 200, 400, 800, 1500):
        r = _calibrate_and_eval(m, s_cal_pool, y_cal_pool, s_te, y_te, sz)
        lab.point("cal_curve", "Uncalibrated NB", sz, r["raw"]["ece"])
        lab.point("cal_curve", "Platt Scaling", sz, r["platt"]["ece"])
        lab.point("cal_curve", "Isotonic PAVA", sz, r["iso"]["ece"])

    # Chart 3: Brier decomposition bars
    lab.chart(
        "brier_bar",
        f"Calibration metrics comparison (cal_size = {cal_size})",
        "metric",
        "score",
        kind="bar",
    )
    for mkey, mlabel in (("ece", "ECE"), ("brier", "Brier score"), ("rel", "Brier Reliability")):
        lab.bar("brier_bar", mlabel, cur["raw"][mkey], "Uncalibrated NB")
        lab.bar("brier_bar", mlabel, cur["platt"][mkey], "Platt Scaling")
        lab.bar("brier_bar", mlabel, cur["iso"][mkey], "Isotonic PAVA")

    a_fit, b_fit = cur["platt_params"]
    lab.metric("ROC-AUC (raw vs Platt)", cur["raw"]["auc"], "", f"Platt = {cur['platt']['auc']:.4f} (strictly preserved!)")
    lab.metric("Uncalibrated NB ECE", cur["raw"]["ece"], "", f"Brier = {cur['raw']['brier']:.4f}, Rel = {cur['raw']['rel']:.4f}")
    lab.metric("Platt Scaling ECE", cur["platt"]["ece"], "", f"a={a_fit:.2f}, b={b_fit:+.2f}, Brier = {cur['platt']['brier']:.4f}")
    lab.metric("Isotonic PAVA ECE", cur["iso"]["ece"], "", f"Brier = {cur['iso']['brier']:.4f}, Rel = {cur['iso']['rel']:.4f}")

    _real_data(m, lab)
    lab.answer("raw_ece", bench["raw"]["ece"])
    lab.answer("platt_ece", bench["platt"]["ece"])

    auc_preserved = abs(bench["platt"]["auc"] - bench["raw"]["auc"]) < 1e-6
    ece_cut = bench["platt"]["ece"] < 0.35 * bench["raw"]["ece"] and bench["iso"]["ece"] < 0.45 * bench["raw"]["ece"]
    rel_cut = bench["platt"]["rel"] < 0.30 * bench["raw"]["rel"] and bench["platt"]["brier"] < bench["raw"]["brier"] - 0.01
    ok = auc_preserved and ece_cut and rel_cut
    lab.goal(
        ok,
        f"ROC-AUC unchanged ({bench['raw']['auc']:.4f} -> {bench['platt']['auc']:.4f}); ECE dropped {bench['raw']['ece']:.3f} -> {bench['platt']['ece']:.3f} (Platt) / {bench['iso']['ece']:.3f} (Iso); Brier {bench['raw']['brier']:.3f} -> {bench['platt']['brier']:.3f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_bankruptcy()
    mu, sd = X[:4000].mean(axis=0), X[:4000].std(axis=0)
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    fit, cal, te = slice(0, 2500), slice(2500, 4000), slice(4000, None)
    A, ya = Z[fit], y[fit]
    f = np.full(len(Z), np.log(ya.mean() / (1.0 - ya.mean())))
    for c, sign in ((1, 1.0), (0, -1.0)):
        mc, vc = A[ya == c].mean(axis=0), A[ya == c].var(axis=0) + 0.05
        f += sign * np.sum(-0.5 * np.log(vc) - 0.5 * (Z - mc) ** 2 / vc, axis=1)
    a, b = m.platt_scaling_fit(f[cal], y[cal])
    lab.chart("real_bank", "Real data: Naive Bayes bankruptcy probabilities (70 correlated ratios)", "predicted probability", "observed failure rate")
    for v in (0.0, 1.0):
        lab.point("real_bank", "perfect calibration", v, v)
    ece = {}
    for name, p in (("raw Naive Bayes", sigmoid(f[te])), ("after Platt scaling", sigmoid(a * f[te] + b))):
        ece[name] = float(m.expected_calibration_error(y[te], p)[0])
        for lo in np.arange(0.0, 1.0, 0.1):
            k = (p >= lo) & (p < lo + 0.1 + 1e-9 * (lo > 0.85))
            if np.sum(k) >= 5:
                lab.point("real_bank", name, float(np.mean(p[k])), float(np.mean(y[te][k])))
    lab.metric("Bankruptcy: ECE", ece["raw Naive Bayes"], "", f"{ece['after Platt scaling']:.3f} after Platt scaling on 1500 held-out firms")
