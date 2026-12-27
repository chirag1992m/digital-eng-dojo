import pathlib
import numpy as np
from cml_lab.real import load_bike, load_breast_cancer, load_wine
from cml_lab.utils import accuracy, rmse
from engine.harness import load_module

CAUSE = "fit_rbf_classifier skips standardization, so large-unit columns push every kernel value between different tumours to about zero"


def run(m, lab):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_d6")
    mods = (("this code", m), ("healthy pipeline", good))

    lab.status("Diagnosing tumours with an RBF kernel", 0.2)
    X, y = load_breast_cancer()
    s = np.where(y == 1, 1, -1)
    lab.chart("rbf", "Real data: breast cancer diagnosis with an RBF kernel (300 training tumours, 269 test)", "evaluated on", "accuracy (%)", kind="bar",
              ref={"y": 100.0 * float(np.mean(y[300:] == 0)), "label": "always say benign"})
    rbf = {}
    for name, mod in mods:
        predict = mod.fit_rbf_classifier(X[:300], s[:300])
        rbf[name] = [100.0 * accuracy(s[:300], predict(X[:300])), 100.0 * accuracy(s[300:], predict(X[300:]))]
        lab.bar("rbf", "training tumours", rbf[name][0], name)
        lab.bar("rbf", "new tumours", rbf[name][1], name)

    lab.status("Inspecting distances column by column", 0.4)
    share = np.var(X[:300], axis=0)
    share = 100.0 * share / np.sum(share)
    top = np.argsort(-share)[:4]
    col = {3: "mean area", 23: "worst area", 13: "area error", 22: "worst perimeter", 2: "mean perimeter"}
    lab.chart("dist", "Real data: share of the average squared distance between two tumours, raw units", "measurement", "share (%)", kind="bar")
    for j in top:
        lab.bar("dist", col.get(int(j), f"column {j}"), float(share[j]), "raw units")
    lab.bar("dist", "other 26 columns", float(100.0 - np.sum(share[top])), "raw units")

    lab.status("Telling red wine from white with nearest neighbors", 0.6)
    W, _, white = load_wine(2000)
    lab.chart("knn", "Real data: red or white wine? 5-NN error on 1200 held-out wines", "training wines", "error (%)", logx=True)
    knn = {}
    for n in (50, 100, 200, 400, 800):
        for name, mod in mods:
            knn[name] = 100.0 * (1.0 - accuracy(white[800:], mod.knn_predict_mixed(W[:n], white[:n], W[800:], k=5)))
            lab.point("knn", name, n, knn[name])

    lab.status("Smoothing noisy rush-hour demand", 0.8)
    B = load_bike()
    c = np.sqrt(B["cnt"][(B["hr"] == 17) & (B["workingday"] == 1)])
    order = np.random.default_rng(0).permutation(len(c))
    tr, te = np.sort(order[:120]), np.sort(order[120:])
    mean, sd = float(np.mean(c[tr])), float(np.std(c[tr]))
    day = np.arange(len(c), dtype=np.float64)[:, None]
    lab.chart("gp", "Real data: 5pm bike rentals on each working day, GP fitted to 120 of 499 days (clipped to -10..50)", "working day", "√rentals")
    for i in te[::4]:
        lab.point("gp", "actual (held out)", i, c[i])
    gp = {}
    for name, mod in mods:
        mu, var = mod.gp_predict_noisy(day[tr], (c[tr] - mean) / sd, day[te], lengthscale=10.0, noise_var=0.4)
        mu = np.nan_to_num(mean + sd * mu, nan=mean, posinf=1e6, neginf=-1e6)
        gp[name] = (rmse(c[te], mu), float(np.mean(sd * np.sqrt(np.nan_to_num(var)))))
        for i, v in list(zip(te, mu))[::4]:
            lab.point("gp", name, i, float(np.clip(v, -10.0, 50.0)))

    lab.metric("Accuracy on new tumours (this code)", rbf["this code"][1], "%", f"training {rbf['this code'][0]:.1f}%; healthy = {rbf['healthy pipeline'][1]:.1f}%")
    lab.metric("Two area columns, share of raw distance", float(np.sum(share[[3, 23]])), "%", "2 of 30 measurements")
    lab.metric("Wine color error (this code)", knn["this code"], "%", f"healthy = {knn['healthy pipeline']:.2f}% with 800 training wines")
    lab.metric("GP test RMSE (this code)", gp["this code"][0], "√rentals", f"healthy = {gp['healthy pipeline'][0]:.2f}; mean σ of the curve {gp['this code'][1]:.3f} vs {gp['healthy pipeline'][1]:.2f}")
    lab.answer("cause", CAUSE)
