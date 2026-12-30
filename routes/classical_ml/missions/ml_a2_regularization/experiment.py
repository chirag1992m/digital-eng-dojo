import numpy as np
from cml_lab.real import load_wine
from cml_lab.utils import mse


def _make_sparse_correlated(n_train=120, n_test=600, d=30, rho=0.65, noise=2.0, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(d)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(cov)
    X_tr = rng.normal(0.0, 1.0, size=(n_train, d)) @ L.T
    X_te = rng.normal(0.0, 1.0, size=(n_test, d)) @ L.T
    w_true = np.zeros(d, dtype=np.float64)
    true_idx = [0, 1, 6, 12, 18]
    w_true[true_idx] = [3.0, 2.5, -2.5, 2.2, -2.0]
    b_true = 4.0
    y_tr = X_tr @ w_true + b_true + rng.normal(0.0, noise, size=n_train)
    y_te = X_te @ w_true + b_true + rng.normal(0.0, noise, size=n_test)
    noise_mask = np.ones(d, dtype=bool)
    noise_mask[true_idx] = False
    return X_tr, y_tr, X_te, y_te, w_true, true_idx, noise_mask


def run(m, lab, l1_ratio=1.0):
    X_tr, y_tr, X_te, y_te, w_true, true_idx, noise_mask = _make_sparse_correlated()
    n_tr = len(X_tr)
    lam_eval = 0.30

    lab.status("Fitting OLS baseline and tracing regularization paths", 0.20)
    w_ols, b_ols = m.ridge_fit(X_tr, y_tr, lam=0.0)
    ols_mse = mse(y_te, X_te @ w_ols + b_ols)

    lams = np.geomspace(0.02, 2.0, 16)
    lab.chart(
        "path",
        f"Coefficient magnitudes along regularization path (l1_ratio = {l1_ratio:g})",
        "λ",
        "|w_j|",
        logx=True,
    )
    lab.chart(
        "mse_curve",
        "Test MSE vs regularization strength λ (n = 120, d = 30, 5 true features)",
        "λ",
        "Test MSE",
        logx=True,
        ref={"y": ols_mse, "label": f"OLS test MSE ({ols_mse:.2f})"},
    )

    for lam in lams:
        lf = float(lam)
        w_act, _ = m.elastic_net_cd(X_tr, y_tr, lam=lf, l1_ratio=l1_ratio, max_iter=400, tol=1e-7)
        lab.point("path", "true w0 (3.0)", lf, float(abs(w_act[0])))
        lab.point("path", "true w1 (2.5)", lf, float(abs(w_act[1])))
        lab.point("path", "true w6 (−2.5)", lf, float(abs(w_act[6])))
        lab.point("path", "max |noise w|", lf, float(np.max(np.abs(w_act[noise_mask]))))

        w_rg, b_rg = m.ridge_fit(X_tr, y_tr, lam=n_tr * lf)
        w_en, b_en = m.elastic_net_cd(X_tr, y_tr, lam=lf, l1_ratio=0.5, max_iter=400, tol=1e-7)
        w_la, b_la = m.elastic_net_cd(X_tr, y_tr, lam=lf, l1_ratio=1.0, max_iter=400, tol=1e-7)
        lab.point("mse_curve", "Ridge (L2)", lf, mse(y_te, X_te @ w_rg + b_rg))
        lab.point("mse_curve", "Elastic Net (α=0.5)", lf, mse(y_te, X_te @ w_en + b_en))
        lab.point("mse_curve", "Lasso (L1)", lf, mse(y_te, X_te @ w_la + b_la))

    lab.status("Evaluating sparsity and test MSE at λ = 0.30", 0.80)
    w_rg_e, b_rg_e = m.ridge_fit(X_tr, y_tr, lam=n_tr * lam_eval)
    w_en_e, b_en_e = m.elastic_net_cd(X_tr, y_tr, lam=lam_eval, l1_ratio=0.5, max_iter=500, tol=1e-8)
    w_la_e, b_la_e = m.elastic_net_cd(X_tr, y_tr, lam=lam_eval, l1_ratio=1.0, max_iter=500, tol=1e-8)
    w_act_e, b_act_e = m.elastic_net_cd(X_tr, y_tr, lam=lam_eval, l1_ratio=l1_ratio, max_iter=500, tol=1e-8)

    ridge_mse = mse(y_te, X_te @ w_rg_e + b_rg_e)
    enet_mse = mse(y_te, X_te @ w_en_e + b_en_e)
    lasso_mse = mse(y_te, X_te @ w_la_e + b_la_e)
    active_mse = mse(y_te, X_te @ w_act_e + b_act_e)

    ols_zeros = int(np.sum(np.abs(w_ols[noise_mask]) < 1e-6))
    ridge_zeros = int(np.sum(np.abs(w_rg_e[noise_mask]) < 1e-6))
    enet_zeros = int(np.sum(np.abs(w_en_e[noise_mask]) < 1e-6))
    lasso_zeros = int(np.sum(np.abs(w_la_e[noise_mask]) < 1e-6))
    active_zeros = int(np.sum(np.abs(w_act_e[noise_mask]) < 1e-6))

    lab.chart(
        "zero_bar",
        f"Noise features zeroed out (of 25) at λ = {lam_eval}",
        "model",
        "exact zeros among 25 noise features",
        kind="bar",
    )
    lab.bar("zero_bar", "OLS", float(ols_zeros), "zeros")
    lab.bar("zero_bar", "Ridge (α=0)", float(ridge_zeros), "zeros")
    lab.bar("zero_bar", "Elastic Net (α=0.5)", float(enet_zeros), "zeros")
    lab.bar("zero_bar", "Lasso (α=1)", float(lasso_zeros), "zeros")

    lab.metric("OLS test MSE", ols_mse, "", "30 active features (0/25 noise zeroed)")
    lab.metric(f"Active (α={l1_ratio:g}) test MSE", active_mse, "", f"at λ = {lam_eval}")
    lab.metric(f"Active (α={l1_ratio:g}) noise zeros", float(active_zeros), "/ 25", f"Lasso={lasso_zeros}/25, Ridge={ridge_zeros}/25")
    lab.metric("Lasso vs Ridge MSE", lasso_mse, "", f"Ridge = {ridge_mse:.2f}, Elastic Net = {enet_mse:.2f}")

    _real_data(m, lab)
    lab.answer("zeros", float(active_zeros))
    lab.answer("lasso_mse", active_mse)

    ok = (lasso_mse < ols_mse) and (lasso_zeros >= 15) and (ridge_zeros == 0)
    lab.goal(
        ok,
        f"At λ={lam_eval}: Lasso MSE={lasso_mse:.2f} < OLS {ols_mse:.2f}, Lasso zeros {lasso_zeros}/25 noise features (>=15), Ridge zeros {ridge_zeros}/25.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, q, _ = load_wine(color="red")
    F = np.hstack([X] + [X[:, [i]] * X[:, [j]] for i in range(11) for j in range(i, 11)])
    mu, sd = F[:150].mean(axis=0), F[:150].std(axis=0)
    A, C, y, yt = (F[:150] - mu) / sd, (F[150:] - mu) / sd, q[:150].astype(float), q[150:].astype(float)
    w0, b0 = m.ridge_fit(A, y, 0.0)
    ols = mse(yt, C @ w0 + b0)
    lab.chart("real_wine", f"Real data: red wine quality, 77 quadratic features, 150 training wines (OLS MSE = {ols:.2f})", "λ", "test MSE", logx=True,
              ref={"y": float(np.var(yt)), "label": "predict the mean"})
    best = {}
    for lam in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3):
        wr, br = m.ridge_fit(A, y, lam * len(A))
        wl, bl = m.elastic_net_cd(A, y, lam=lam, l1_ratio=1.0)
        for name, w, b in (("Ridge", wr, br), ("Lasso", wl, bl)):
            v = mse(yt, C @ w + b)
            lab.point("real_wine", name, lam, v)
            if v < best.get(name, (9e9, 0))[0]:
                best[name] = (v, int(np.sum(np.abs(w) > 1e-8)))
    lab.metric("Wine: OLS test MSE", ols, "", f"best Lasso {best['Lasso'][0]:.2f} with {best['Lasso'][1]} of 77 features, best Ridge {best['Ridge'][0]:.2f}")
