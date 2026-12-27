import pathlib
import numpy as np
from cml_lab.real import load_bike
from cml_lab.utils import rmse
from engine.harness import load_module

CAUSE = "rank_feature_importances reports in-sample impurity reduction, which rewards high-cardinality noise that trees can split endlessly"
NAMES = ["is_daytime", "working_day", "season", "clear_weather", "row_id (random)"]


def _bike(rng):
    """400 training and 1600 test hours of real DC bike rentals; target is the square root of the hourly count."""
    B = load_bike()
    i = rng.permutation(len(B["cnt"]))[:2000]
    y = np.sqrt(B["cnt"][i])
    coarse = np.column_stack([B["hr"][i] >= 7, B["workingday"][i], B["season"][i], B["weathersit"][i] == 1, rng.uniform(size=2000)]).astype(np.float64)
    full = np.column_stack([B[k][i] for k in ("hr", "temp", "hum", "workingday", "windspeed", "yr")])
    return coarse, full, y


def run(m, lab):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_c6")
    mods = (("this code", m), ("healthy pipeline", good))
    coarse, full, target = _bike(np.random.default_rng(0))
    X, X_val, y, y_val = coarse[:400], coarse[400:], target[:400], target[400:]

    lab.status("Ranking features on a bike rental table with a random row ID", 0.2)
    lab.chart("imp", "Real data: what drives hourly bike rentals? Share of total importance", "feature", "importance (%)", kind="bar")
    share = {}
    for name, mod in mods:
        imp = np.maximum(mod.rank_feature_importances(mod.fit_random_forest(X, y, n_trees=20, seed=0), X_val, y_val, seed=0), 0.0)
        share[name] = 100.0 * imp / max(float(np.sum(imp)), 1e-12)
        for label, v in zip(NAMES, share[name]):
            lab.bar("imp", label, float(v), name)

    lab.status("Tracking boosting round by round", 0.5)
    F_tr, F_te, t_tr, t_te = full[:400], full[400:], target[:400], target[400:]
    lab.chart("gbdt", "Real data: boosting test RMSE of √rentals by round", "boosting round", "test RMSE", ref={"y": float(np.std(t_te)), "label": "predict the mean"})
    gb = {}
    for name, mod in mods:
        model = mod.fit_gbdt_regressor(F_tr, t_tr, n_trees=30, lr=0.15)
        pred = np.full(len(F_te), model.init)
        lab.point("gbdt", name, 0, rmse(t_te, pred))
        for i, t in enumerate(model.trees, start=1):
            pred = pred + model.lr * t.predict(F_te)
            if i % 2 == 0:
                lab.point("gbdt", name, i, rmse(t_te, pred))
        gb[name] = rmse(t_te, pred)

    lab.status("Growing the forest tree by tree", 0.8)
    lab.chart("forest", "Real data: forest test RMSE of √rentals by number of trees", "number of trees", "test RMSE")
    rf = {}
    for name, mod in mods:
        P = np.array([t.predict(F_te) for t in mod.fit_random_forest(F_tr, t_tr, n_trees=20, seed=0).trees])
        for b in range(1, 21):
            lab.point("forest", name, b, rmse(t_te, np.mean(P[:b], axis=0)))
        rf[name] = (rmse(t_te, np.mean(P, axis=0)), float(np.mean(np.std(P, axis=0))))

    rank = 1 + int(np.sum(share["this code"] > share["this code"][4]))
    lab.metric("Random ID importance (this code)", float(share["this code"][4]), "%", f"ranked #{rank}; healthy = {share['healthy pipeline'][4]:.1f}%")
    lab.metric("Boosting test RMSE (this code)", gb["this code"], "", f"healthy = {gb['healthy pipeline']:.2f}")
    lab.metric("Forest test RMSE (this code)", rf["this code"][0], "", f"healthy = {rf['healthy pipeline'][0]:.2f}")
    lab.metric("Spread between trees (this code)", rf["this code"][1], "", f"healthy = {rf['healthy pipeline'][1]:.2f}")
    lab.answer("cause", CAUSE)
