import pathlib
import numpy as np
from stat_lab.real import load_monthly
from engine.harness import load_module

CAUSE = "Random 80/20 shuffling leaks adjacent future timestamps into training"


def make_persistent_series(ar_phi=0.97, n=500, seed=14):
    """Persistent latent state + trend drift + measurement noise (classic backtest-leakage trap)."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n, dtype=np.float64)
    u = rng.normal(0.0, 0.55, size=n)
    for t in range(1, n):
        s[t] = float(ar_phi) * s[t - 1] + u[t]
    # Gentle non-stationary trend when persistence is high, plus observation noise
    drift = np.linspace(0.0, 14.0 * max(0.0, float(ar_phi) - 0.5) / 0.47, n)
    y = s + drift + rng.normal(0.0, 1.00, size=n)
    return y


def chronological_test_r2(series, coeffs, intercept, train_frac=0.8):
    p = len(coeffs)
    n = len(series) - p
    X = np.empty((n, p), dtype=np.float64)
    for k in range(p):
        X[:, k] = series[p - 1 - k : len(series) - 1 - k]
    y = series[p:]
    split = int(n * train_frac)
    y_te = y[split:]
    y_hat = intercept + X[split:] @ coeffs
    ss_res = float(np.sum((y_te - y_hat) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def run_bandit(select_fn, probs, T=1000, n_seeds=25, c=0.8):
    best_p = float(np.max(probs))
    K = len(probs)
    cum = np.zeros(T, dtype=np.float64)
    best_share = 0.0
    for s in range(n_seeds):
        rng = np.random.default_rng(s + 100)
        rewards_sum = np.zeros(K, dtype=np.float64)
        counts = np.zeros(K, dtype=np.float64)
        reg = 0.0
        for t in range(T):
            arm = int(select_fn(rewards_sum, counts, t + 1, c=c))
            r = 1.0 if rng.random() < probs[arm] else 0.0
            rewards_sum[arm] += r
            counts[arm] += 1.0
            reg += best_p - float(probs[arm])
            cum[t] += reg
        best_share += float(counts[-1]) / T
    return cum / n_seeds, 100.0 * best_share / n_seeds


def run(m, lab, ar_phi=0.97):
    ar_phi = float(ar_phi)
    healthy = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_f6")

    lab.status("1/3 Auditing AR(p) forecaster validation split", 0.15)
    series = make_persistent_series(ar_phi=ar_phi, n=500, seed=14)
    r2_code, c_code, b_code = m.evaluate_ar_forecaster(series, p=5, train_frac=0.8, seed=0)
    r2_good, c_good, b_good = healthy.evaluate_ar_forecaster(series, p=5, train_frac=0.8, seed=0)
    r2_live = chronological_test_r2(series, c_good, b_good, train_frac=0.8)

    lab.chart("r2", f"Forecaster reported R² vs honest chronological R² (φ = {ar_phi})",
              "evaluation", "R²", kind="bar")
    lab.bar("r2", "Reported backtest R²", r2_code, "this code")
    lab.bar("r2", "Reported backtest R²", r2_good, "fixed pipeline")
    lab.bar("r2", "True live future R²", r2_live, "this code")
    lab.bar("r2", "True live future R²", r2_live, "fixed pipeline")

    lab.status("2/3 Auditing cross-series feature correlation screen", 0.5)
    spurious_code, spurious_good = [], []
    for s in range(50):
        r = np.random.default_rng(s + 20)
        a = np.cumsum(r.normal(0.0, 1.0, size=250))
        b = np.cumsum(r.normal(0.0, 1.0, size=250))
        spurious_code.append(abs(m.check_series_correlation(a, b)))
        spurious_good.append(abs(healthy.check_series_correlation(a, b)))
    rng_real = np.random.default_rng(99)
    dx = rng_real.normal(0.0, 1.0, size=250)
    dy = 0.75 * dx + 0.66 * rng_real.normal(0.0, 1.0, size=250)
    real_code = abs(m.check_series_correlation(np.cumsum(dx), np.cumsum(dy)))
    real_good = abs(healthy.check_series_correlation(np.cumsum(dx), np.cumsum(dy)))

    lab.chart("corr", "Feature correlation screen: independent random walks vs true signal",
              "pair type", "mean |r|", kind="bar")
    lab.bar("corr", "50 independent walks (spurious)", float(np.mean(spurious_code)), "this code")
    lab.bar("corr", "50 independent walks (spurious)", float(np.mean(spurious_good)), "fixed pipeline")
    lab.bar("corr", "Correlated returns (real signal)", real_code, "this code")
    lab.bar("corr", "Correlated returns (real signal)", real_good, "fixed pipeline")

    lab.status("3/3 Auditing UCB bandit router over 25 seeds × 1,000 rounds", 0.8)
    probs = np.array([0.25, 0.35, 0.42, 0.48, 0.58], dtype=np.float64)
    reg_code, best_code = run_bandit(m.ucb_select_arm, probs, T=1000, n_seeds=25, c=0.8)
    reg_good, best_good = run_bandit(healthy.ucb_select_arm, probs, T=1000, n_seeds=25, c=0.8)

    lab.chart("bandit", "Bandit router cumulative regret (5 arms, best p* = 0.58)",
              "round t", "cumulative regret")
    for t in range(0, 1000, 20):
        lab.point("bandit", "this code", t + 1, float(reg_code[t]))
        lab.point("bandit", "fixed pipeline", t + 1, float(reg_good[t]))
    lab.point("bandit", "this code", 1000, float(reg_code[-1]))
    lab.point("bandit", "fixed pipeline", 1000, float(reg_good[-1]))

    lab.metric("Reported R² (this code)", r2_code, "", f"true future R² = {r2_live:.3f}")
    lab.metric("Reported R² (fixed)", r2_good, "", f"inflation gap = {r2_code - r2_good:+.3f}")
    lab.metric("Spurious |r| (this code)", float(np.mean(spurious_code)), "", f"fixed = {np.mean(spurious_good):.3f}")
    lab.metric("Bandit regret (this code)", float(reg_code[-1]), "at T=1000", f"{best_code:.1f}% pulls on best arm")
    lab.metric("Bandit regret (fixed)", float(reg_good[-1]), "at T=1000", f"{best_good:.1f}% pulls on best arm")

    _real_data(m, lab)
    lab.answer("cause", CAUSE)


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_f6_real")
    co2, jobless, industry = load_monthly()
    lab.chart("real_corr", "Real data: monthly CO2 at Mauna Loa vs US industrial production, 1959-2024", "pipeline", "reported |correlation|", kind="bar")
    r = {name: float(mod.check_series_correlation(co2, industry)) for name, mod in (("this code", m), ("fixed pipeline", good))}
    for name, v in r.items():
        lab.bar("real_corr", name, abs(v), "|r|")
    lab.metric("CO2 vs industrial production: r (this code)", r["this code"], "", f"month-to-month changes: {r['fixed pipeline']:.2f}")
    keep = jobless[:732]
    fit = {name: float(mod.evaluate_ar_forecaster(keep, p=5, train_frac=0.8, seed=0)[0]) for name, mod in (("this code", m), ("fixed pipeline", good))}
    lab.metric("US unemployment 1959-2019: one-month R² (this code)", fit["this code"], "", f"fixed = {fit['fixed pipeline']:.3f}")
