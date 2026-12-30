import numpy as np
from cml_lab.real import load_digits, load_restaurant_ratings
from cml_lab.utils import rmse


def _predict(model, u, i):
    mu, bu, bi, P, Q = model
    return mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], axis=1)


def _planted(seed=0, nu=100, ni=60, k=4, noise=0.4):
    """Simulated ratings with a known rank, so the best rank can be checked."""
    rng = np.random.default_rng(seed)
    full = 3.0 + rng.normal(0, 0.4, nu)[:, None] + rng.normal(0, 0.4, ni)[None, :] + 0.6 * rng.normal(size=(nu, k)) @ rng.normal(size=(k, ni))
    seen = rng.random((nu, ni)) < 0.4
    noisy = full + rng.normal(0, noise, size=full.shape)
    a, b = np.where(seen), np.where(~seen)
    return (*a, noisy[a]), (*b, noisy[b])


def _cv(m, u, i, r, rank, reg, folds, nu, ni):
    pred = np.zeros(len(r))
    for f in range(folds.max() + 1):
        tr, te = folds != f, folds == f
        pred[te] = _predict(m.biased_mf_als((u[tr], i[tr], r[tr]), nu, ni, rank=rank, reg=reg, steps=6), u[te], i[te])
    return rmse(r, pred)


def run(m, lab, rank=4):
    rank = int(rank)
    X, _ = load_digits(500)

    lab.status("Splitting digit images into non-negative parts", 0.1)
    lab.chart("nmf_err", "Real data: rebuilding 500 digit images from r parts", "parts r", "relative error (%)")
    norm = float(np.linalg.norm(X))
    S = np.linalg.svd(X, compute_uv=False)
    err = {}
    for q in (2, 4, 7, 10, 16):
        W, H, _ = m.nmf_fit(X, q, steps=150)
        err[q] = 100.0 * float(np.linalg.norm(X - W @ H)) / norm
        lab.point("nmf_err", "NMF", q, err[q])
        lab.point("nmf_err", "SVD (best possible)", q, 100.0 * float(np.sqrt(np.sum(S[q:] ** 2))) / norm)
        if q == 10:
            parts = H
    Vt = np.linalg.svd(X, full_matrices=False)[2][:10]
    off = lambda A: 100.0 * float(np.mean(np.abs(A) < 0.05 * np.abs(A).max(axis=1, keepdims=True)))
    tile = parts[:5] / parts[:5].max(axis=1, keepdims=True)
    lab.heat("parts", "Real data: 5 of 10 NMF parts, each an 8 by 8 patch of ink", np.round(np.hstack([t.reshape(8, 8) for t in tile]), 3).tolist(), "five parts side by side", "row")

    lab.status("Predicting restaurant ratings", 0.45)
    u, i, r = load_restaurant_ratings()
    nu, ni = int(u.max()) + 1, int(i.max()) + 1
    folds = np.random.default_rng(0).permutation(len(r)) % 5
    base = _cv(m, u, i, r, 0, 3.0, folds, nu, ni)
    glob = rmse(r, np.array([np.mean(r[folds != f]) for f in range(5)])[folds])
    real = {q: _cv(m, u, i, r, q, 3.0, folds, nu, ni) for q in (2, 4, 10)}
    lab.chart("rest", "Real data: 1161 restaurant ratings (0 to 2), 5-fold test error", "model", "RMSE", kind="bar")
    lab.bar("rest", "global mean", glob, "RMSE")
    lab.bar("rest", "user + item bias", base, "RMSE")
    for q, v in real.items():
        lab.bar("rest", f"bias + {q} factors", v, "RMSE")

    lab.status("Recovering a planted rank", 0.75)
    tr, te = _planted()
    lab.chart("ranks", "Simulated ratings with true rank 4: which rank predicts best?", "rank", "RMSE", ref={"y": 0.4, "label": "noise floor"})
    sim = {}
    for q in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        fit = m.biased_mf_als(tr, 100, 60, rank=q, reg=0.3, steps=10)
        sim[q] = rmse(te[2], _predict(fit, te[0], te[1]))
        lab.point("ranks", "missing ratings", q, sim[q])
        lab.point("ranks", "ratings it was fitted on", q, rmse(tr[2], _predict(fit, tr[0], tr[1])))
    best = min(sim, key=sim.get)

    lab.metric("Restaurants: bias-only RMSE", base, "", f"global mean {glob:.3f}")
    lab.metric(f"Restaurants: RMSE with {rank} factors", real[rank], "", f"{100 * (1 - real[rank] / base):+.1f}% vs biases alone")
    lab.metric(f"Simulated: RMSE at rank {rank}", sim[rank], "", f"best rank {best} gives {sim[best]:.2f}; biases alone {sim[0]:.2f}")
    lab.metric("NMF part entries near zero", off(parts), "%", f"SVD components {off(Vt):.0f}%, and SVD needs negative ink")

    lab.answer("bias_gain", 100.0 * (1.0 - base / glob))
    lab.answer("factor_gain", 100.0 * (1.0 - real[4] / base))
    ok = base < glob and best in (3, 4, 5) and off(parts) > 2.0 * off(Vt)
    lab.goal(ok, f"Biases cut restaurant RMSE {glob:.3f} -> {base:.3f}; on simulated data rank {best} wins ({sim[best]:.2f} vs {sim[10]:.2f} at rank 10); {off(parts):.0f}% of NMF part entries are near zero vs {off(Vt):.0f}% for SVD.")
