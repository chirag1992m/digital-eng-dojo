import time
import numpy as np
from cml_lab.real import load_wine
from cml_lab.utils import accuracy, binary_log_loss, sigmoid


def _data():
    """White wines: 11 lab measurements, y = 1 when tasters rated the wine 6 or better."""
    X, q, _ = load_wine(color="white")
    y = (q >= 6).astype(np.int64)
    return X[:600], y[:600], X[600:], y[600:]


def _staged(clf, X, y):
    Xb = clf._bin(X)
    F = np.full(len(X), clf.init_)
    out = [binary_log_loss(y, sigmoid(F))]
    for t in clf.trees_:
        F = F + clf.lr * clf._tree_values(t, Xb)
        out.append(binary_log_loss(y, sigmoid(F)))
    return out


def _leaves(node):
    return [node[1]] if node[0] == "leaf" else _leaves(node[3]) + _leaves(node[4])


def _exact_scan(X, g, h, lam):
    """Sort-based exact split search: the O(d n log n) baseline that histograms replace."""
    best = 0.0
    G, H = g.sum(), h.sum()
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j])
        gl, hl = np.cumsum(g[o])[:-1], np.cumsum(h[o])[:-1]
        best = max(best, float(np.max(0.5 * (gl**2 / (hl + lam) + (G - gl) ** 2 / (H - hl + lam) - G * G / (H + lam)))))
    return best


def run(m, lab, reg_lambda=1.0):
    X_tr, y_tr, X_te, y_te = _data()
    kw = dict(n_estimators=120, lr=0.2, max_depth=4, min_child_weight=0.0, n_bins=32)

    lab.status("Sweeping L2 leaf shrinkage", 0.15)
    lab.chart("lam_curve", "Real data: is a white wine rated 6 or better? Test log-loss by reg_lambda (600 training wines, 4298 test)", "boosting round", "test log-loss")
    res = {}
    for lam in (0.01, 1.0, 10.0):
        clf = m.XGBoostBinary(reg_lambda=lam, **kw).fit(X_tr, y_tr)
        cur = _staged(clf, X_te, y_te)
        for r in list(range(0, 121, 4)):
            lab.point("lam_curve", f"lambda = {lam:g}", r, cur[r])
        vals = np.concatenate([_leaves(t) for t in clf.trees_])
        res[lam] = dict(final=cur[-1], best=min(cur), acc=100.0 * accuracy(y_te, clf.predict(X_te)),
                        leaf=float(np.max(np.abs(vals))), train=binary_log_loss(y_tr, clf.predict_proba(X_tr)))

    lab.status("Sweeping the per-split price gamma", 0.5)
    lab.chart("gamma_bar", f"Leaves grown and test log-loss vs gamma (lambda = {reg_lambda:g})", "gamma", "total leaves", kind="bar")
    gam = {}
    for gm in (0.0, 0.5, 2.0):
        clf = m.XGBoostBinary(reg_lambda=reg_lambda, gamma=gm, **kw).fit(X_tr, y_tr)
        gam[gm] = (sum(len(_leaves(t)) for t in clf.trees_), binary_log_loss(y_te, clf.predict_proba(X_te)))
        lab.bar("gamma_bar", f"gamma = {gm:g} (loss {gam[gm][1]:.2f})", gam[gm][0], "total leaves")

    lab.status("Timing histogram search against an exact scan", 0.8)
    lab.chart("speed", "Time to find one root split (10 features)", "rows n", "milliseconds", logx=True, logy=True)
    rng = np.random.default_rng(0)
    speed = 0.0
    for n in (2000, 10000, 50000):
        X = rng.normal(0.0, 1.0, size=(n, 10))
        g, h = rng.normal(0.0, 1.0, size=n), np.full(n, 0.25)
        Xb = np.minimum(31, np.floor(32 * sigmoid(1.7 * X))).astype(np.int64)
        t_h, t_e = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            m.best_xgb_split_hist(Xb, g, h, n_bins=32)
            t_h.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            _exact_scan(X, g, h, 1.0)
            t_e.append(time.perf_counter() - t0)
        lab.point("speed", "histogram (32 bins)", n, 1000 * min(t_h))
        lab.point("speed", "exact sorted scan", n, 1000 * min(t_e))
        speed = min(t_e) / max(min(t_h), 1e-9)

    r = res[reg_lambda]
    lab.metric(f"Test log-loss (lambda = {reg_lambda:g})", r["final"], "", f"accuracy = {r['acc']:.1f}%, train log-loss = {r['train']:.3f}")
    lab.metric("Log-loss at lambda = 0.01", res[0.01]["final"], "", f"best round was {res[0.01]['best']:.3f}")
    lab.metric("Largest leaf |w|", r["leaf"], "", f"lambda = 0.01 reaches {res[0.01]['leaf']:.1f}")
    lab.metric("Histogram speedup at n = 50k", speed, "x", "for one root split")

    leaf_cut = 100.0 * (1.0 - gam[2.0][0] / gam[0.0][0])
    lab.answer("loss_ratio", res[0.01]["final"] / res[10.0]["final"])
    lab.answer("leaf_cut", leaf_cut)
    ok = res[10.0]["final"] < res[1.0]["final"] < res[0.01]["final"] and gam[2.0][0] < 0.5 * gam[0.0][0]
    lab.goal(ok, f"Final log-loss {res[0.01]['final']:.2f} -> {res[1.0]['final']:.2f} -> {res[10.0]['final']:.2f} as lambda grows; gamma = 2 cuts leaves by {leaf_cut:.0f}%.")
