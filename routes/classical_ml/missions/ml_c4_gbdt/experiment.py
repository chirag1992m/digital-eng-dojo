import numpy as np
from cml_lab.real import load_bike
from cml_lab.datasets import make_friedman1, make_two_moons
from cml_lab.utils import accuracy, binary_log_loss, rmse


def _staged_rmse(reg, X_te, y_te):
    pred = np.full(len(X_te), reg.init_, dtype=np.float64)
    rounds, rmses = [0], [rmse(y_te, pred)]
    n_tot = len(reg.trees_)
    for idx, t in enumerate(reg.trees_, start=1):
        pred += reg.learning_rate * t.predict(X_te)
        if idx in (1, 2, 4, 6, 10) or idx % 5 == 0 or idx == n_tot:
            rounds.append(idx)
            rmses.append(rmse(y_te, pred))
    return rounds, rmses


def run(m, lab, lr=0.15):
    X_tr, y_tr_clean = make_friedman1(n=240, d=6, noise=1.0, seed=7)
    X_te, y_te = make_friedman1(n=200, d=6, noise=1.0, seed=42)

    # Inject 5% severe target outliers (+35 / -35) into training targets only
    rng = np.random.default_rng(13)
    y_tr_out = y_tr_clean.copy()
    n_out = max(1, int(round(0.05 * len(y_tr_clean))))
    out_idx = rng.choice(len(y_tr_clean), size=n_out, replace=False)
    y_tr_out[out_idx] += np.where(np.arange(n_out) % 2 == 0, 35.0, -35.0)

    lab.status("Comparing Squared vs Huber GBDT under 5% target outliers", 0.25)
    gb_sq = m.GradientBoostingRegressor(n_estimators=70, learning_rate=lr, max_depth=3, loss="squared").fit(X_tr, y_tr_out)
    gb_hb = m.GradientBoostingRegressor(n_estimators=70, learning_rate=lr, max_depth=3, loss="huber", huber_delta=1.5).fit(X_tr, y_tr_out)

    r_sq, tr_sq = _staged_rmse(gb_sq, X_te, y_te)
    r_hb, tr_hb = _staged_rmse(gb_hb, X_te, y_te)

    lab.chart(
        "huber_vs_sq",
        f"Clean test RMSE on 5%-outlier Friedman1 (lr = {lr})",
        "boosting round M",
        "clean test RMSE",
    )
    for r, v in zip(r_sq, tr_sq):
        lab.point("huber_vs_sq", "Squared loss GBDT", r, v)
    for r, v in zip(r_hb, tr_hb):
        lab.point("huber_vs_sq", "Huber loss GBDT (delta=1.5)", r, v)

    lab.status("Sweeping learning rates and tree depth on clean Friedman1", 0.6)
    lab.chart(
        "lr_sweep",
        "Learning rate shrinkage sweep on clean Friedman1 (depth = 3)",
        "boosting round M",
        "test RMSE",
    )
    lr_final = {}
    for eta in (0.05, 0.15, 0.5):
        reg = m.GradientBoostingRegressor(n_estimators=70, learning_rate=eta, max_depth=3, loss="squared").fit(X_tr, y_tr_clean)
        rr, vv = _staged_rmse(reg, X_te, y_te)
        lr_final[eta] = vv[-1]
        for r, v in zip(rr, vv):
            lab.point("lr_sweep", f"lr = {eta}", r, v)

    d1 = m.GradientBoostingRegressor(n_estimators=70, learning_rate=lr, max_depth=1, loss="squared").fit(X_tr, y_tr_clean)
    d3 = m.GradientBoostingRegressor(n_estimators=70, learning_rate=lr, max_depth=3, loss="squared").fit(X_tr, y_tr_clean)
    rmse_d1 = rmse(y_te, d1.predict(X_te))
    rmse_d3 = rmse(y_te, d3.predict(X_te))

    lab.chart("depth_bar", f"Interaction depth & outlier robustness comparison (lr = {lr})", "model", "clean test RMSE", kind="bar")
    lab.bar("depth_bar", "Outlier: Squared", tr_sq[-1], "RMSE")
    lab.bar("depth_bar", "Outlier: Huber", tr_hb[-1], "RMSE")
    lab.bar("depth_bar", "Clean: Depth-1 stumps", rmse_d1, "RMSE")
    lab.bar("depth_bar", "Clean: Depth-3 trees", rmse_d3, "RMSE")

    lab.status("Fitting binary log-loss GBDT with Newton leaves on two-moons", 0.85)
    Xm_tr, ym_tr = make_two_moons(n=240, noise=0.20, seed=7)
    Xm_te, ym_te = make_two_moons(n=240, noise=0.20, seed=42)
    clf = m.GradientBoostingBinaryClassifier(n_estimators=60, learning_rate=lr, max_depth=3).fit(Xm_tr, ym_tr)
    bin_probs = clf.predict_proba(Xm_te)
    bin_acc = 100.0 * accuracy(ym_te, clf.predict(Xm_te))
    bin_ll = binary_log_loss(ym_te, bin_probs)

    huber_gain = 100.0 * (1.0 - tr_hb[-1] / tr_sq[-1])
    depth_gain = 100.0 * (1.0 - rmse_d3 / rmse_d1)

    lab.metric("Outlier Squared RMSE", tr_sq[-1], "", "chases ±35 target spikes")
    lab.metric("Outlier Huber RMSE", tr_hb[-1], "", f"{huber_gain:+.1f}% vs Squared")
    lab.metric("Depth-3 vs Depth-1", rmse_d3, "", f"{depth_gain:+.1f}% vs stumps ({rmse_d1:.2f})")
    lab.metric("Binary GBDT test acc", bin_acc, "%", f"log-loss = {bin_ll:.3f}")

    _real_data(m, lab)
    lab.answer("huber_gain", huber_gain)
    lab.answer("depth_gain", depth_gain)

    if abs(lr - 0.15) < 1e-9:
        b_huber_gain, b_d1, b_d3, b_bin_acc = huber_gain, rmse_d1, rmse_d3, bin_acc
    else:
        b_sq = m.GradientBoostingRegressor(n_estimators=70, learning_rate=0.15, max_depth=3, loss="squared").fit(X_tr, y_tr_out)
        b_hb = m.GradientBoostingRegressor(n_estimators=70, learning_rate=0.15, max_depth=3, loss="huber", huber_delta=1.5).fit(X_tr, y_tr_out)
        b_huber_gain = 100.0 * (1.0 - rmse(y_te, b_hb.predict(X_te)) / rmse(y_te, b_sq.predict(X_te)))
        b_d1_m = m.GradientBoostingRegressor(n_estimators=70, learning_rate=0.15, max_depth=1, loss="squared").fit(X_tr, y_tr_clean)
        b_d1, b_d3 = rmse(y_te, b_d1_m.predict(X_te)), lr_final[0.15]
        b_clf = m.GradientBoostingBinaryClassifier(n_estimators=60, learning_rate=0.15, max_depth=3).fit(Xm_tr, ym_tr)
        b_bin_acc = 100.0 * accuracy(ym_te, b_clf.predict(Xm_te))

    ok = b_huber_gain > 30.0 and b_d3 < b_d1 and b_bin_acc > 88.0
    lab.goal(
        ok,
        f"At lr=0.15: Huber cuts outlier RMSE by {b_huber_gain:.1f}% (>30%), depth-3 ({b_d3:.2f}) beats depth-1 ({b_d1:.2f}), "
        f"binary GBDT acc={b_bin_acc:.1f}% (>88%).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    B = load_bike()
    i = np.random.default_rng(0).permutation(len(B["cnt"]))[:2400]
    X = np.column_stack([B[k] for k in ("hr", "temp", "hum", "workingday", "windspeed", "weathersit", "mnth", "yr")])[i]
    y = np.sqrt(B["cnt"][i])
    lab.chart("real_bike", "Real data: hourly bike rentals in Washington DC (400 training hours, 2000 test)", "boosting round", "test RMSE of √rentals",
              ref={"y": float(np.std(y[400:])), "label": "predict the mean"})
    out = {}
    for d in (1, 3):
        reg = m.GradientBoostingRegressor(n_estimators=70, learning_rate=0.15, max_depth=d, loss="squared").fit(X[:400], y[:400])
        rounds, curve = _staged_rmse(reg, X[400:], y[400:])
        for r, v in zip(rounds, curve):
            lab.point("real_bike", f"depth {d}", r, v)
        out[d] = curve[-1]
    lab.metric("Bike rentals: depth-3 RMSE", out[3], "", f"stumps {out[1]:.2f}: rush hour only matters on working days, so interactions count")
