import pathlib
import numpy as np
from cml_lab.real import load_bike
from cml_lab.utils import rmse
from engine.harness import load_module

CAUSE = "fit_stacked_ensemble trains the meta-learner on in-sample base predictions, so it trusts the model that memorized its own training rows"
WEATHER = ["temp", "atemp", "hum", "windspeed"]


def run(m, lab):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_f6")
    mods = (("this code", m), ("healthy pipeline", good))
    B = load_bike()
    y = np.sqrt(B["cnt"])
    order = np.random.default_rng(0).permutation(len(y))

    lab.status("Stacking ridge and 1-NN on hourly bike rentals", 0.2)
    ang = B["hr"] * np.pi / 12.0
    X = np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), B["temp"], B["hum"], B["windspeed"], B["workingday"], B["yr"]])
    te = order[4000:6000]
    lab.chart("stack", "Real data: stacked bike rental forecast, test error by training size", "training hours", "test RMSE of √rentals", logx=True)
    lab.chart("weights", "Weight the meta-learner gives each base model (400 training hours)", "base model", "weight", kind="bar")
    err, wts = {}, {}
    for n in (100, 200, 400, 800):
        tr = order[:n]
        for name, mod in mods:
            pred, w = mod.fit_stacked_ensemble(X[tr], y[tr], X[te])
            err[name, n], wts[name, n] = rmse(y[te], pred), w
            lab.point("stack", name, n, err[name, n])
    for name, _ in mods:
        for base, v in zip(("ridge", "1-nearest-neighbor"), wts[name, 400]):
            lab.bar("weights", base, float(v), name)

    lab.status("Encoding a 2016-level calendar slot", 0.55)
    slot = (((B["mnth"] - 1) * 7 + B["weekday"]) * 24 + B["hr"]).astype(np.int64)
    tr = order[:1500]
    lab.chart("encode", "Real data: target-encoded month × weekday × hour slot (1500 training hours)", "rows", "correlation with √rentals", kind="bar")
    enc = {}
    for name, mod in mods:
        a, b = mod.target_encode_category(slot[tr], y[tr], slot[te])
        enc[name] = (float(np.corrcoef(a, y[tr])[0, 1]), float(np.corrcoef(b, y[te])[0, 1]))
        lab.bar("encode", "training rows", enc[name][0], name)
        lab.bar("encode", "new rows", enc[name][1], name)

    lab.status("Checking the drift monitor", 0.8)
    W = np.column_stack([B[k] for k in WEATHER])
    mild, extreme = np.isin(B["season"], (2, 4)), np.isin(B["season"], (1, 3))
    lab.chart("temps", "Real data: temperature in spring + autumn vs winter + summer (nearly the same mean)", "temperature (scaled 0 to 1)", "share of hours (%)")
    for name, q in (("spring + autumn (reference)", mild), ("winter + summer (current)", extreme)):
        h, e = np.histogram(W[q, 0], bins=12, range=(0.0, 1.0))
        for c, v in zip(0.5 * (e[1:] + e[:-1]), 100.0 * h / h.sum()):
            lab.point("temps", name, float(c), float(v))
    flags = {name: int(np.sum(mod.check_feature_drift(W[mild], W[extreme]))) for name, mod in mods}

    lab.metric("Stack test RMSE (this code)", err["this code", 400], "", f"healthy = {err['healthy pipeline', 400]:.2f}, 400 training hours")
    lab.metric("Weight on 1-NN (this code)", float(wts["this code", 400][1]), "", f"healthy = {wts['healthy pipeline', 400][1]:.2f}")
    lab.metric("Encoding correlation, training rows (this code)", enc["this code"][0], "", f"{enc['this code'][1]:.2f} on new rows; healthy = {enc['healthy pipeline'][0]:.2f} and {enc['healthy pipeline'][1]:.2f}")
    lab.metric("Weather columns flagged (this code)", flags["this code"], "/ 4", f"healthy = {flags['healthy pipeline']}; temperature mean moved only {abs(W[mild, 0].mean() - W[extreme, 0].mean()):.3f}")
    lab.answer("cause", CAUSE)
