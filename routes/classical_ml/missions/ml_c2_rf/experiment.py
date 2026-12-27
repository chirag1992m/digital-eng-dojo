import numpy as np
from cml_lab.real import load_bike
from cml_lab.datasets import make_friedman1
from cml_lab.utils import rmse


def _mean_tree_corr(forest, X_te):
    """Breiman's rho: average pairwise correlation between the predictions of two trees."""
    P = np.array([t.predict(X_te) for t in forest.trees_], dtype=np.float64)
    stds = np.std(P, axis=1)
    if np.any(stds < 1e-12):
        return 1.0
    C = np.corrcoef(P)
    b = len(forest.trees_)
    return float((np.sum(C) - b) / max(1, b * (b - 1)))


def _staged_curves(forest, X_tr, y_tr, X_te, y_te):
    n_trees = len(forest.trees_)
    test_sum = np.zeros(len(X_te), dtype=np.float64)
    oob_sum = np.zeros(len(X_tr), dtype=np.float64)
    oob_cnt = np.zeros(len(X_tr), dtype=np.int64)
    has_masks = bool(getattr(forest, "oob_masks_", None) and len(forest.oob_masks_) == n_trees)

    bs, test_rmses, oob_rmses = [], [], []
    for b, tree in enumerate(forest.trees_, start=1):
        test_sum += tree.predict(X_te)
        if has_masks:
            mask = forest.oob_masks_[b - 1]
            if np.any(mask):
                oob_sum[mask] += tree.predict(X_tr[mask])
                oob_cnt[mask] += 1
        if b in (1, 2, 3, 5) or b % 3 == 0 or b == n_trees:
            bs.append(b)
            test_rmses.append(rmse(y_te, test_sum / b))
            if has_masks and np.sum(oob_cnt > 0) >= 20:
                valid = oob_cnt > 0
                oob_rmses.append(rmse(y_tr[valid], oob_sum[valid] / oob_cnt[valid]))
            else:
                oob_rmses.append(None)
    return bs, test_rmses, oob_rmses


def run(m, lab, max_features=4):
    X_tr, y_tr = make_friedman1(n=320, d=10, noise=1.5, seed=7)
    X_te, y_te = make_friedman1(n=240, d=10, noise=1.5, seed=42)

    lab.status("Fitting single tree, Bagging (d=10), and Random Forest", 0.25)
    single = m.DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, max_features=None, seed=7).fit(X_tr, y_tr)
    single_rmse = rmse(y_te, single.predict(X_te))

    bag = m.RandomForestRegressor(n_estimators=50, max_depth=8, max_features=10, seed=7).fit(X_tr, y_tr)
    lab.status(f"Growing 50-tree Random Forest (max_features={max_features})", 0.6)
    rf = m.RandomForestRegressor(n_estimators=50, max_depth=8, max_features=max_features, seed=7).fit(X_tr, y_tr)

    bs_bag, bag_te, _ = _staged_curves(bag, X_tr, y_tr, X_te, y_te)
    bs_rf, rf_te, rf_oob = _staged_curves(rf, X_tr, y_tr, X_te, y_te)

    lab.chart(
        "rmse_trees",
        f"Test & OOB RMSE vs number of trees on Friedman1 (max_features = {max_features})",
        "number of trees B",
        "RMSE",
        ref={"y": single_rmse, "label": f"single tree ({single_rmse:.2f})"},
    )
    for b, v in zip(bs_bag, bag_te):
        lab.point("rmse_trees", "Bagging test (max_features=10)", b, v)
    for b, vt, vo in zip(bs_rf, rf_te, rf_oob):
        lab.point("rmse_trees", f"RF test (max_features={max_features})", b, vt)
        if vo is not None:
            lab.point("rmse_trees", f"RF OOB (max_features={max_features})", b, vo)

    lab.status("Measuring pairwise tree correlation rho", 0.85)
    rho_bag = _mean_tree_corr(bag, X_te)
    rho_rf = _mean_tree_corr(rf, X_te)

    rf_test_rmse = rmse(y_te, rf.predict(X_te))
    bag_test_rmse = rmse(y_te, bag.predict(X_te))
    valid_oob = np.isfinite(rf.oob_prediction_)
    rf_oob_rmse = rmse(y_tr[valid_oob], rf.oob_prediction_[valid_oob])
    oob_frac_pct = 100.0 * float(np.mean([np.mean(mask) for mask in rf.oob_masks_])) if getattr(rf, "oob_masks_", None) else 36.8
    rf_gain_pct = 100.0 * (1.0 - rf_test_rmse / single_rmse)

    lab.chart("corr_bar", "Ensemble RMSE & pairwise tree correlation rho", "model", "value", kind="bar")
    lab.bar("corr_bar", "Single tree", single_rmse, "Test RMSE")
    lab.bar("corr_bar", "Bagging (m=10)", bag_test_rmse, "Test RMSE")
    lab.bar("corr_bar", f"RF (m={max_features})", rf_test_rmse, "Test RMSE")
    lab.bar("corr_bar", "Bagging (m=10)", rho_bag, "Tree corr rho")
    lab.bar("corr_bar", f"RF (m={max_features})", rho_rf, "Tree corr rho")

    lab.metric("Single tree RMSE", single_rmse, "", "depth=8 baseline")
    lab.metric("RF test RMSE", rf_test_rmse, "", f"{rf_gain_pct:+.1f}% vs single tree")
    lab.metric("RF OOB RMSE", rf_oob_rmse, "", f"OOB R2 = {float(rf.oob_score_):.3f}")
    lab.metric("Mean OOB fraction", oob_frac_pct, "%", "theory 1/e = 36.8%")
    lab.metric("Tree correlation rho", rho_rf, "", f"Bagging rho = {rho_bag:.3f}")

    _real_data(m, lab)
    lab.answer("oob_frac", oob_frac_pct)
    lab.answer("rf_gain", rf_gain_pct)

    if max_features == 4:
        b_rf_rmse, b_oob_rmse, b_rho = rf_test_rmse, rf_oob_rmse, rho_rf
    else:
        rf4 = m.RandomForestRegressor(n_estimators=50, max_depth=8, max_features=4, seed=7).fit(X_tr, y_tr)
        b_rf_rmse = rmse(y_te, rf4.predict(X_te))
        v4 = np.isfinite(rf4.oob_prediction_)
        b_oob_rmse = rmse(y_tr[v4], rf4.oob_prediction_[v4])
        b_rho = _mean_tree_corr(rf4, X_te)

    b_gain = 100.0 * (1.0 - b_rf_rmse / single_rmse)
    ok = b_gain > 15.0 and abs(b_oob_rmse - b_rf_rmse) < 0.45 and b_rho < rho_bag
    lab.goal(
        ok,
        f"At max_features=4: RF test RMSE={b_rf_rmse:.2f} ({b_gain:.1f}% below single tree {single_rmse:.2f}), "
        f"OOB RMSE={b_oob_rmse:.2f} (gap {abs(b_oob_rmse - b_rf_rmse):.2f}), rho={b_rho:.3f} < Bagging {rho_bag:.3f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    B = load_bike()
    i = np.random.default_rng(0).permutation(len(B["cnt"]))[:2400]
    X = np.column_stack([B[k] for k in ("hr", "temp", "hum", "workingday", "windspeed", "weathersit", "mnth", "yr")])[i]
    y = np.sqrt(B["cnt"][i])
    lab.chart("real_bike", "Real data: hourly bike rentals in Washington DC (400 training hours, 2000 test)", "model", "test RMSE of √rentals", kind="bar",
              ref={"y": float(np.std(y[400:])), "label": "predict the mean"})
    tree = m.DecisionTreeRegressor(max_depth=12).fit(X[:400], y[:400])
    single = rmse(y[400:], tree.predict(X[400:]))
    lab.bar("real_bike", "single tree", single, "RMSE")
    out = {}
    for k in (2, 4, 8):
        out[k] = rmse(y[400:], m.RandomForestRegressor(n_estimators=20, max_depth=10, max_features=k).fit(X[:400], y[:400]).predict(X[400:]))
        lab.bar("real_bike", f"forest, {k} of 8 features" if k < 8 else "bagging, all 8 features", out[k], "RMSE")
    lab.metric("Bike rentals: bagging RMSE", out[8], "", f"single tree {single:.2f}, forest with 2 features {out[2]:.2f}")
