import time
import numpy as np
from cml_lab.real import load_digits
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy, pairwise_sq_dists, train_test_split


def _exact_kr_predict(X_tr, y_tr, X_te, gamma=1.5, lam=1e-2):
    K_tr = np.exp(-gamma * pairwise_sq_dists(X_tr, X_tr))
    K_te = np.exp(-gamma * pairwise_sq_dists(X_te, X_tr))
    alpha = np.linalg.solve(K_tr + lam * np.eye(len(X_tr)), y_tr)
    return K_te @ alpha


def run(m, lab, D=128):
    gamma, lam = 1.5, 1e-2

    lab.status("Verifying Bochner's theorem: max |Z Z^T - K_rbf| vs D", 0.2)
    X_sub, _ = make_two_moons(n=80, noise=0.14, seed=3)
    K_exact = np.exp(-gamma * pairwise_sq_dists(X_sub, X_sub))
    Ds_err = [16, 32, 64, 128, 256, 512, 1024]

    lab.chart(
        "bochner_err",
        "Kernel approximation error |Z Z^T - K_rbf| vs feature count D",
        "Random Fourier Features D",
        "approximation error",
        logx=True,
        logy=True,
    )
    max_by_D, rmse_by_D = {}, {}
    for dv in Ds_err:
        maxs, rmses = [], []
        for s in range(30):
            W, b = m.sample_rff_params(X_sub.shape[1], dv, gamma=gamma, seed=s)
            Z = m.rff_transform(X_sub, W, b)
            diff = Z @ Z.T - K_exact
            maxs.append(float(np.max(np.abs(diff))))
            rmses.append(float(np.sqrt(np.mean(diff * diff))))
        me = float(np.mean(maxs))
        re = float(np.mean(rmses))
        max_by_D[dv] = me
        rmse_by_D[dv] = re
        lab.point("bochner_err", "max |Z Z^T - K|", dv, me)
        lab.point("bochner_err", "RMSE(Z Z^T, K)", dv, re)
        lab.point("bochner_err", "theory ~ 0.85 / sqrt(D)", dv, 0.85 / float(np.sqrt(dv)))

    lab.status("Comparing RFF Ridge vs exact RBF Kernel Ridge on two moons", 0.55)
    X_m, y01 = make_two_moons(n=600, noise=0.16, seed=7)
    y_m = np.where(y01 == 1, 1.0, -1.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X_m, y_m, test_size=0.25, seed=7)

    exact_scores = _exact_kr_predict(X_tr, y_tr, X_te, gamma=gamma, lam=lam)
    exact_acc = 100.0 * accuracy(y_te, np.where(exact_scores >= 0.0, 1.0, -1.0))

    lab.chart(
        "moons_acc",
        "Two moons (n=600) test accuracy: RFF Ridge vs exact RBF Kernel Ridge",
        "Random Fourier Features D",
        "test accuracy (%)",
        logx=True,
        ref={"y": exact_acc, "label": "exact RBF Kernel Ridge"},
    )
    acc_by_D = {}
    for dv in [16, 32, 64, 128, 256, 512]:
        scores = m.rff_ridge_fit_predict(X_tr, y_tr, X_te, D=dv, gamma=gamma, lam=lam, seed=0)
        acc = 100.0 * accuracy(y_te, np.where(scores >= 0.0, 1.0, -1.0))
        acc_by_D[dv] = acc
        lab.point("moons_acc", "RFF Ridge", dv, acc)

    lab.status("Benchmarking O(n^3) exact solve vs O(nD^2) RFF solve", 0.82)
    lab.chart(
        "speed_cmp",
        f"Solve time as sample size n grows (RFF D = {D} vs exact n x n)",
        "training samples n",
        "wall time (ms)",
        logy=True,
    )
    t_exact_big, t_rff_big = 0.0, 0.0
    for nv in [200, 400, 800, 1200]:
        Xn, yn01 = make_two_moons(n=nv + 100, noise=0.16, seed=11)
        yn = np.where(yn01 == 1, 1.0, -1.0)
        Xtr_n, Xte_n, ytr_n = Xn[:nv], Xn[nv:], yn[:nv]
        t0 = time.perf_counter()
        _exact_kr_predict(Xtr_n, ytr_n, Xte_n, gamma=gamma, lam=lam)
        te_ms = max(0.05, 1000.0 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        m.rff_ridge_fit_predict(Xtr_n, ytr_n, Xte_n, D=D, gamma=gamma, lam=lam, seed=0)
        tr_ms = max(0.05, 1000.0 * (time.perf_counter() - t0))
        lab.point("speed_cmp", "Exact Kernel Ridge O(n^3)", nv, te_ms)
        lab.point("speed_cmp", f"RFF Ridge (D={D}) O(nD^2)", nv, tr_ms)
        if nv == 1200:
            t_exact_big, t_rff_big = te_ms, tr_ms

    err_ratio = rmse_by_D[32] / max(rmse_by_D[512], 1e-12)
    rff_sel_acc = acc_by_D.get(D, acc_by_D[128])
    rff_256_acc = acc_by_D[256]
    max_drop = max_by_D[16] / max(max_by_D[1024], 1e-12)

    lab.metric("RMSE drop (D=32 -> 512)", err_ratio, "x", "theory sqrt(16) = 4.0x")
    lab.metric(f"RFF Ridge acc (D={D})", rff_sel_acc, "%", f"exact RBF = {exact_acc:.1f}%")
    lab.metric("Max |Z Z^T - K| (D=1024)", max_by_D[1024], "", f"{max_drop:.1f}x smaller than D=16")
    lab.metric("Speedup at n=1200", t_exact_big / max(t_rff_big, 1e-6), "x", f"{t_rff_big:.1f} ms vs {t_exact_big:.1f} ms")

    _real_data(m, lab)
    lab.answer("err_ratio", err_ratio)
    lab.answer("rff_acc", rff_sel_acc)

    ok = (max_drop > 4.0) and (abs(rff_256_acc - exact_acc) <= 3.0) and (rff_256_acc >= 93.0)
    lab.goal(
        ok,
        f"Max kernel error dropped {max_drop:.1f}x from D=16 to D=1024 (>4x); RFF(D=256) scored {rff_256_acc:.1f}% vs exact {exact_acc:.1f}% (gap {abs(rff_256_acc - exact_acc):.1f} pp).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, d = load_digits()
    y = np.where(d >= 5, 1.0, -1.0)
    exact = _exact_kr_predict(X[:1000], y[:1000], X[1000:], gamma=0.05, lam=0.01)
    ref = 100.0 * accuracy(y[1000:], np.where(exact >= 0, 1.0, -1.0))
    lab.chart("real_digits", "Real data: digits 0-4 vs 5-9 in 64 dimensions (1000 train, 797 test)", "Random Fourier Features D", "test accuracy (%)", logx=True,
              ref={"y": ref, "label": f"exact kernel ridge ({ref:.1f}%)"})
    out = {}
    for D in (16, 32, 64, 128, 256, 512):
        s = m.rff_ridge_fit_predict(X[:1000], y[:1000], X[1000:], D=D, gamma=0.05, lam=0.01, seed=0)
        out[D] = 100.0 * accuracy(y[1000:], np.where(s >= 0, 1.0, -1.0))
        lab.point("real_digits", "RFF Ridge", D, out[D])
    lab.metric("Digits: RFF accuracy at D = 512", out[512], "%", f"exact kernel {ref:.1f}%, D = 32 only {out[32]:.1f}%")
