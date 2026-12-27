import pathlib
import numpy as np
from cml_lab.real import load_parkinsons
from cml_lab.datasets import make_grouped_patients, make_imbalanced_fraud
from cml_lab.utils import accuracy, sigmoid
from engine.harness import load_module

CAUSE = "cv_feature_selected_auc selects top-k features using labels from the entire dataset before splitting CV folds"


def _fit_quick_probs(X, y):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    tr = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    te = np.concatenate([pos[len(pos) // 2 :], neg[len(neg) // 2 :]])
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    Xb = np.column_stack([X_tr, np.ones(len(X_tr), dtype=np.float64)])
    theta = np.zeros(Xb.shape[1], dtype=np.float64)
    p0 = float(np.mean(y_tr))
    theta[-1] = float(np.log(p0 / (1.0 - p0)))
    reg = np.diag([1e-2] * X.shape[1] + [1e-6])
    for _ in range(10):
        p = sigmoid(Xb @ theta)
        g = (Xb.T @ (p - y_tr)) / len(y_tr) + reg @ theta
        w = np.maximum(p * (1.0 - p), 1e-12)
        H = (Xb.T * w) @ Xb / len(y_tr) + reg
        theta -= np.linalg.solve(H, g)
    probs_te = sigmoid(X_te @ theta[:-1] + theta[-1])
    return y_te, probs_te


def run(m, lab, n_features=1200):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_b6")

    # --- Bug 1: Pre-CV feature selection leakage on 100% pure noise ---
    lab.status("Diagnosing feature-selection leakage across pure-noise dimensionality", 0.25)
    lab.chart(
        "leak_curve",
        "Reported CV ROC-AUC on 100% pure random Gaussian noise (n = 120, top_k = 12)",
        "number of pure-noise features d",
        "CV ROC-AUC",
        ref={"y": 0.50, "label": "true AUC on pure noise (0.50)"},
    )
    dims = [100, 300, 600, 1200, 2000, 2500]
    rng = np.random.default_rng(42)
    X_big = rng.normal(0.0, 1.0, size=(120, max(dims)))
    y_noise = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    auc_this_cur, auc_good_cur = 0.5, 0.5
    for d in dims:
        Xd = X_big[:, :d]
        a_m = float(m.cv_feature_selected_auc(Xd, y_noise, top_k=12, k_folds=5, seed=0))
        a_g = float(good.cv_feature_selected_auc(Xd, y_noise, top_k=12, k_folds=5, seed=0))
        lab.point("leak_curve", "this code", d, a_m)
        lab.point("leak_curve", "healthy pipeline", d, a_g)
        if d == n_features:
            auc_this_cur, auc_good_cur = a_m, a_g

    # --- Bug 2: Group leakage on repeated patient visits ---
    lab.status("Diagnosing patient-group leakage on repeated visits", 0.55)
    Xg, yg, groups = make_grouped_patients(n_groups=60, per_group=6, d=8, seed=42)
    pat_this = float(m.evaluate_patient_model(Xg, yg, groups, k_folds=5, seed=0))
    pat_good = float(good.evaluate_patient_model(Xg, yg, groups, k_folds=5, seed=0))

    # --- Bug 3: Accuracy-maximizing threshold trap on 2% fraud ---
    lab.status("Diagnosing threshold selection on 2%-positive fraud (20:1 FN:FP cost)", 0.85)
    Xf, yf = make_imbalanced_fraud(n=4000, pos_rate=0.02, seed=42)
    y_te, probs_te = _fit_quick_probs(Xf, yf)
    cost_fp, cost_fn = 1.0, 20.0

    t_this = float(m.pick_best_threshold(y_te, probs_te, cost_fp=cost_fp, cost_fn=cost_fn))
    t_good = float(good.pick_best_threshold(y_te, probs_te, cost_fp=cost_fp, cost_fn=cost_fn))

    def _eval_t(t):
        pred = (probs_te >= t).astype(np.int64)
        fp = float(np.sum((y_te == 0) & (pred == 1)))
        fn = float(np.sum((y_te == 1) & (pred == 0)))
        rec = 100.0 * float(np.mean(pred[y_te == 1] == 1))
        acc = 100.0 * accuracy(y_te, pred)
        return acc, rec, cost_fp * fp + cost_fn * fn

    acc_this, rec_this, cost_this = _eval_t(t_this)
    acc_good, rec_good, cost_good = _eval_t(t_good)

    lab.chart(
        "diag_auc",
        "Validation ROC-AUC: this code vs healthy pipeline",
        "benchmark",
        "ROC-AUC",
        kind="bar",
    )
    lab.bar("diag_auc", f"Pure noise (d={n_features})", auc_this_cur, "this code")
    lab.bar("diag_auc", f"Pure noise (d={n_features})", auc_good_cur, "healthy pipeline")
    lab.bar("diag_auc", "Grouped patients", pat_this, "this code")
    lab.bar("diag_auc", "Grouped patients", pat_good, "healthy pipeline")

    lab.chart(
        "diag_thr",
        "Fraud threshold outcomes on 2%-positive traffic (cost_fn = $20, cost_fp = $1)",
        "metric",
        "value",
        kind="bar",
    )
    lab.bar("diag_thr", "Accuracy (%)", acc_this, "this code")
    lab.bar("diag_thr", "Accuracy (%)", acc_good, "healthy pipeline")
    lab.bar("diag_thr", "Fraud recall (%)", rec_this, "this code")
    lab.bar("diag_thr", "Fraud recall (%)", rec_good, "healthy pipeline")

    lab.metric(f"Pure-noise AUC (d={n_features})", auc_this_cur, "", f"healthy = {auc_good_cur:.3f} (true = 0.500)")
    lab.metric("Patient model AUC (this code)", pat_this, "", f"healthy GroupKFold = {pat_good:.3f}")
    lab.metric("Picked threshold (this code)", t_this, "", f"healthy = {t_good:.2f}, recall = {rec_this:.0f}% vs {rec_good:.0f}%")
    lab.metric("Fraud dollar cost (this code)", cost_this, "$", f"healthy = ${cost_good:.0f}")

    _real_data(m, lab)
    lab.answer("cause", CAUSE)


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y, groups = load_parkinsons()
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_ml_b6_real")
    a, g = float(m.evaluate_patient_model(X, y, groups)), float(good.evaluate_patient_model(X, y, groups))
    lab.chart("real_park", "Real data: Parkinson's from voice, 195 recordings of 32 speakers", "pipeline", "reported AUC", kind="bar", ref={"y": 0.5, "label": "coin flip"})
    lab.bar("real_park", "this code", a, "AUC")
    lab.bar("real_park", "healthy pipeline", g, "AUC")
    lab.metric("Parkinson's voice AUC (this code)", a, "", f"healthy = {g:.2f} on speakers it has never heard")
