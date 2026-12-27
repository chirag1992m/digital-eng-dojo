import pathlib
import numpy as np
from cml_lab.real import load_digits, load_wine
from cml_lab.utils import rmse
from engine.harness import load_module

CAUSE = "fit_ridge_shifted penalizes the intercept along with the weights, dragging predictions toward zero"


def run(m, lab):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_a6")
    W, quality, _ = load_wine(color="white")

    lab.status("Checking ridge predictions against target level", 0.2)
    lab.chart("ridge_bias", "Real data: ridge predicting total sulfur dioxide (mg/L) in white wine, mean error (prediction − actual)", "ridge λ", "mean error", logx=True,
              ref={"y": 0.0, "label": "unbiased"})
    other = np.delete(W, 6, axis=1)
    Z = (other - other[:100].mean(axis=0)) / other[:100].std(axis=0)
    X, y, X_te, y_te = Z[:100], W[:100, 6], Z[100:], W[100:, 6]
    bias = {}
    for lam in (0.1, 0.5, 2.0, 5.0, 10.0, 20.0, 50.0):
        for name, mod in (("this code", m), ("healthy pipeline", good)):
            w, b = mod.fit_ridge_shifted(X, y, lam)
            e = X_te @ w + b - y_te
            lab.point("ridge_bias", name, lam, float(np.mean(e)))
            if lam == 10.0:
                bias[name] = (float(np.mean(e)), float(np.sqrt(np.mean(e * e))))

    lab.status("Checking gradient descent on mixed-scale features", 0.55)
    R, t = W[:1000], quality[:1000].astype(np.float64)
    preds = {name: mod.train_scaled_gd(R[:700], t[:700], R[700:], lr=0.2, steps=300) for name, mod in (("this code", m), ("healthy pipeline", good))}
    lab.chart("gd_scatter", "Real data: predicted vs actual white wine quality on held-out wines", "actual", "predicted", kind="scatter")
    for name, p in preds.items():
        for a, b in zip(t[700:760], p[:60]):
            lab.point("gd_scatter", name, float(a), float(b))
    gd = {k: rmse(t[700:], p) for k, p in preds.items()}

    lab.status("Checking softmax on increasingly confident logits", 0.85)
    D, d = load_digits(400)
    centers = np.array([D[d == k].mean(axis=0) for k in range(10)])
    base = D @ centers.T - 0.5 * np.sum(centers**2, axis=1)
    lab.chart("softmax_ok", "Real data: handwritten digits with valid softmax probabilities as logits are scaled up", "logit scale", "finite rows (%)", logx=True)
    finite = {}
    for sc in (1.0, 10.0, 100.0, 300.0, 600.0, 1000.0, 2000.0):
        for name, mod in (("this code", m), ("healthy pipeline", good)):
            with np.errstate(all="ignore"):
                P = mod.softmax_probs(base * sc)
            finite[name] = 100.0 * float(np.mean(np.all(np.isfinite(P), axis=1)))
            lab.point("softmax_ok", name, sc, finite[name])

    lab.metric("Ridge mean error (this code)", bias["this code"][0], "", f"at λ = 10; healthy = {bias['healthy pipeline'][0]:+.2f}")
    lab.metric("Ridge test RMSE (this code)", bias["this code"][1], "", f"healthy = {bias['healthy pipeline'][1]:.2f}")
    lab.metric("Scaled GD test RMSE (this code)", gd["this code"], "", f"healthy = {gd['healthy pipeline']:.2f}")
    lab.metric("Finite softmax rows (this code)", finite["this code"], "%", f"at logit scale 2000; healthy = {finite['healthy pipeline']:.0f}%")

    lab.answer("cause", CAUSE)
