import numpy as np
from cml_lab.real import load_bike
from cml_lab.datasets import make_friedman1
from cml_lab.utils import pairwise_sq_dists, rmse, standardize_apply, standardize_fit, train_test_split


class _RidgeBase:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)

    def fit(self, X, y):
        self.mu_, self.sd_ = standardize_fit(X)
        Xs = standardize_apply(X, self.mu_, self.sd_)
        self.y_mean_ = float(np.mean(y))
        d = Xs.shape[1]
        self.w_ = np.linalg.solve(Xs.T @ Xs + self.alpha * np.eye(d), Xs.T @ (y - self.y_mean_))
        return self

    def predict(self, X):
        Xs = standardize_apply(X, self.mu_, self.sd_)
        return Xs @ self.w_ + self.y_mean_


class _RBFKernelRidgeBase:
    def __init__(self, gamma=1.2, alpha=0.35):
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64).copy()
        self.y_mean_ = float(np.mean(y))
        K = np.exp(-self.gamma * pairwise_sq_dists(self.X_, self.X_))
        self.dual_ = np.linalg.solve(K + self.alpha * np.eye(len(self.X_)), y - self.y_mean_)
        return self

    def predict(self, X):
        K_te = np.exp(-self.gamma * pairwise_sq_dists(np.asarray(X, dtype=np.float64), self.X_))
        return K_te @ self.dual_ + self.y_mean_


class _DeepTreeBase:
    """Unpruned greedy CART regressor: captures sharp interactions but memorizes training noise."""

    def __init__(self, max_depth=14, min_samples_leaf=1):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.root_ = None

    def _build(self, X, y, depth):
        m, d = X.shape
        val = float(np.mean(y))
        if depth >= self.max_depth or m < 2 * self.min_samples_leaf or float(np.var(y)) < 1e-12:
            return (val,)
        yc = y - val
        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0
        for j in range(d):
            col = X[:, j]
            order = np.argsort(col, kind="mergesort")
            xs = col[order]
            ys = yc[order]
            sl = np.cumsum(ys)[:-1]
            nl = np.arange(1, m, dtype=np.float64)
            valid = xs[:-1] < xs[1:]
            if not np.any(valid):
                continue
            gains = np.where(valid, (sl * sl) * (m / (nl * (m - nl))), -1.0)
            idx = int(np.argmax(gains))
            if gains[idx] > best_gain:
                best_gain = float(gains[idx])
                best_feat = j
                best_thr = 0.5 * float(xs[idx] + xs[idx + 1])
        if best_feat < 0:
            return (val,)
        left_mask = X[:, best_feat] <= best_thr
        if not np.any(left_mask) or np.all(left_mask):
            return (val,)
        return (
            best_feat,
            best_thr,
            self._build(X[left_mask], y[left_mask], depth + 1),
            self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def fit(self, X, y):
        self.root_ = self._build(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), 0)
        return self

    def _pred_node(self, node, X):
        if len(node) == 1:
            return np.full(len(X), node[0], dtype=np.float64)
        feat, thr, left, right = node
        out = np.empty(len(X), dtype=np.float64)
        go_left = X[:, feat] <= thr
        if np.any(go_left):
            out[go_left] = self._pred_node(left, X[go_left])
        if np.any(~go_left):
            out[~go_left] = self._pred_node(right, X[~go_left])
        return out

    def predict(self, X):
        return self._pred_node(self.root_, np.asarray(X, dtype=np.float64))


def run(m, lab, reg_lambda=1.0):
    reg_lambda = float(reg_lambda)
    X, y = make_friedman1(n=450, d=8, noise=1.2, seed=7)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, seed=7)

    names = ["Ridge Linear", "RBF Kernel Ridge", "Deep Reg Tree"]
    factories = [
        lambda: _RidgeBase(alpha=1.0),
        lambda: _RBFKernelRidgeBase(gamma=1.2, alpha=0.35),
        lambda: _DeepTreeBase(max_depth=14, min_samples_leaf=1),
    ]

    lab.status("Building 5-fold out-of-fold meta-features on Friedman1", 0.3)
    Z_oof, full_models = m.build_oof_meta_features(X_tr, y_tr, factories, k_folds=5, seed=0)

    lab.status(f"Fitting honest OOF meta-learner vs leaky in-sample meta-learner (λ = {reg_lambda})", 0.65)
    w_oof, b_oof = m.fit_stacking_meta(Z_oof, y_tr, reg_lambda=reg_lambda)
    pred_oof = m.stacking_predict(X_te, full_models, w_oof, b_oof)

    # Anti-pattern: fit meta-learner on IN-SAMPLE training predictions!
    Z_insample = np.column_stack([mdl.predict(X_tr) for mdl in full_models])
    w_in, b_in = m.fit_stacking_meta(Z_insample, y_tr, reg_lambda=reg_lambda)
    pred_in = m.stacking_predict(X_te, full_models, w_in, b_in)

    # Individual base learners and simple equal-weight average
    base_te_preds = [mdl.predict(X_te) for mdl in full_models]
    base_tr_rmses = [rmse(y_tr, Z_insample[:, j]) for j in range(3)]
    base_te_rmses = [rmse(y_te, p) for p in base_te_preds]
    pred_avg = np.mean(np.column_stack(base_te_preds), axis=1)

    rmse_avg = rmse(y_te, pred_avg)
    rmse_oof = rmse(y_te, pred_oof)
    rmse_in = rmse(y_te, pred_in)
    best_base_rmse = min(base_te_rmses)

    lab.chart("rmse_cmp", f"Test RMSE on Friedman1 (meta Ridge λ = {reg_lambda})", "model", "test RMSE", kind="bar")
    for name, tr_r, te_r in zip(names, base_tr_rmses, base_te_rmses):
        lab.bar("rmse_cmp", name, tr_r, "train RMSE")
        lab.bar("rmse_cmp", name, te_r, "test RMSE")
    lab.bar("rmse_cmp", "Simple Average", rmse(y_tr, np.mean(Z_insample, axis=1)), "train RMSE")
    lab.bar("rmse_cmp", "Simple Average", rmse_avg, "test RMSE")
    lab.bar("rmse_cmp", "In-Sample Stack (leaky)", rmse(y_tr, Z_insample @ w_in + b_in), "train RMSE")
    lab.bar("rmse_cmp", "In-Sample Stack (leaky)", rmse_in, "test RMSE")
    lab.bar("rmse_cmp", "OOF Stack (honest)", rmse(y_tr, Z_oof @ w_oof + b_oof), "train RMSE")
    lab.bar("rmse_cmp", "OOF Stack (honest)", rmse_oof, "test RMSE")

    lab.chart("weights", f"Meta-learner weights (λ = {reg_lambda}): OOF vs leaky In-Sample", "base learner", "meta weight w_j", kind="bar")
    for name, wo, wi in zip(names, w_oof, w_in):
        lab.bar("weights", name, float(wo), "OOF Stacking (honest)")
        lab.bar("weights", name, float(wi), "In-Sample Stacking (leaky)")

    lab.status("Sweeping meta-learner regularization λ", 0.88)
    lab.chart("lam_curve", "OOF Stacking test RMSE across meta-learner λ", "reg_lambda", "test RMSE", logx=True)
    for lam in [0.01, 0.1, 1.0, 5.0, 20.0, 100.0]:
        wl, bl = m.fit_stacking_meta(Z_oof, y_tr, reg_lambda=lam)
        rl = rmse(y_te, m.stacking_predict(X_te, full_models, wl, bl))
        lab.point("lam_curve", "OOF Stacking", lam, rl)
        lab.point("lam_curve", "Simple Average", lam, rmse_avg)

    # Fixed λ=1.0 benchmark for consistent prediction grading & goal
    w_oof_b, b_oof_b = m.fit_stacking_meta(Z_oof, y_tr, reg_lambda=1.0)
    w_in_b, b_in_b = m.fit_stacking_meta(Z_insample, y_tr, reg_lambda=1.0)
    rmse_oof_b = rmse(y_te, m.stacking_predict(X_te, full_models, w_oof_b, b_oof_b))
    rmse_in_b = rmse(y_te, m.stacking_predict(X_te, full_models, w_in_b, b_in_b))

    lab.metric("OOF Stack test RMSE", rmse_oof, "", f"best single base = {best_base_rmse:.3f}, avg = {rmse_avg:.3f}")
    lab.metric("In-Sample Stack test RMSE", rmse_in, "", f"train RMSE = {rmse(y_tr, Z_insample @ w_in + b_in):.3f} (memorized!)")
    lab.metric("Leaky tree weight", float(w_in[2]), "", f"honest OOF tree weight = {float(w_oof[2]):.3f}")
    lab.metric("OOF vs In-Sample gain", rmse_in - rmse_oof, "RMSE", "lower test error by avoiding leakage")

    _real_data(m, lab)
    lab.answer("insample_tree_weight", float(w_in_b[2]))
    lab.answer("oof_vs_insample_gain", float(rmse_in_b - rmse_oof_b))

    ok = (
        rmse_oof_b < best_base_rmse
        and rmse_oof_b < rmse_avg
        and (rmse_in_b - rmse_oof_b) > 0.5
        and float(w_in_b[2]) > 0.85
    )
    lab.goal(
        ok,
        f"OOF Stack RMSE = {rmse_oof_b:.3f} beats best base ({best_base_rmse:.3f}), simple avg ({rmse_avg:.3f}), and leaky In-Sample ({rmse_in_b:.3f}, tree w={float(w_in_b[2]):.2f}).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    B = load_bike()
    i = np.random.default_rng(0).permutation(len(B["cnt"]))[:2400]
    X = np.column_stack([B[k] for k in ("hr", "temp", "hum", "workingday", "windspeed", "weathersit", "mnth", "yr")])[i]
    y = np.sqrt(B["cnt"][i])
    X = np.column_stack([np.sin(X[:, 0] * np.pi / 12), np.cos(X[:, 0] * np.pi / 12), X[:, 0] / 23.0, X[:, 1:5], X[:, 7]])
    fac = [lambda: _RidgeBase(alpha=1.0), lambda: _RBFKernelRidgeBase(gamma=1.0, alpha=0.3), lambda: _DeepTreeBase(max_depth=10, min_samples_leaf=3)]
    names = ["Ridge", "RBF kernel ridge", "Deep tree"]
    A, C, ya, yt = X[:400], X[400:], y[:400], y[400:]
    Z, models = m.build_oof_meta_features(A, ya, fac, k_folds=5, seed=0)
    w, b = m.fit_stacking_meta(Z, ya, reg_lambda=1.0)
    out = {n: rmse(yt, f.predict(C)) for n, f in zip(names, models)}
    best = min(out.values())
    out["Simple average"] = rmse(yt, np.mean([f.predict(C) for f in models], axis=0))
    out["OOF stack"] = rmse(yt, m.stacking_predict(C, models, w, b))
    lab.chart("real_bike", "Real data: hourly bike rentals in Washington DC (400 training hours, 2000 test)", "model", "test RMSE of √rentals", kind="bar")
    for n, v in out.items():
        lab.bar("real_bike", n, v, "RMSE")
    lab.metric("Bike rentals: OOF stack RMSE", out["OOF stack"], "", f"best single model {best:.2f}, simple average {out['Simple average']:.2f}")
