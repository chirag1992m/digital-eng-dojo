import numpy as np
from cml_lab.utils import sigmoid


def test_cv_feature_selected_auc_honest_on_noise(m):
    """cv_feature_selected_auc stays near 0.50 on 100% pure random Gaussian noise"""
    rng = np.random.default_rng(101)
    X_noise = rng.normal(0.0, 1.0, size=(120, 1500))
    y_noise = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    auc = m.cv_feature_selected_auc(X_noise, y_noise, top_k=12, k_folds=5, seed=0)
    assert auc < 0.65, f"expected ~0.50 AUC on pure noise, got {auc:.3f} (feature selection leaked labels before CV!)"


def test_cv_feature_selected_auc_keeps_real_signal(m):
    """cv_feature_selected_auc still achieves >0.85 AUC when real informative features exist"""
    rng = np.random.default_rng(202)
    n, d = 140, 200
    y = np.array([0] * 70 + [1] * 70, dtype=np.int64)
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 3] += 1.8 * (2 * y - 1)
    X[:, 17] -= 1.5 * (2 * y - 1)
    auc = m.cv_feature_selected_auc(X, y, top_k=6, k_folds=5, seed=0)
    assert auc > 0.85, f"expected >0.85 AUC on real signal, got {auc:.3f}"


def test_evaluate_patient_model_no_group_leakage(m):
    """evaluate_patient_model groups by patient so patient fingerprints cannot leak across folds"""
    rng = np.random.default_rng(303)
    n_patients, visits = 240, 6
    groups = np.repeat(np.arange(n_patients), visits)
    # Random patient fingerprints with labels independent of features -> unseen patient AUC must be ~0.50
    fingerprints = rng.normal(0.0, 2.5, size=(n_patients, 6))
    patient_y = rng.integers(0, 2, size=n_patients)
    X = fingerprints[groups] + rng.normal(0.0, 0.15, size=(n_patients * visits, 6))
    y = patient_y[groups]
    auc_unseen = m.evaluate_patient_model(X, y, groups, k_folds=5, seed=0)
    assert auc_unseen < 0.65, f"expected ~0.50 AUC on label-independent patients, got {auc_unseen:.3f} (patient IDs leaked!)"

    # Real cross-patient signal must still yield high AUC
    patient_y_sig = (fingerprints[:, 0] + fingerprints[:, 1] > 0.0).astype(np.int64)
    auc_sig = m.evaluate_patient_model(X, patient_y_sig[groups], groups, k_folds=5, seed=0)
    assert auc_sig > 0.80, f"expected >0.80 AUC on true cross-patient signal, got {auc_sig:.3f}"


def test_pick_best_threshold_minimizes_cost(m):
    """pick_best_threshold minimizes asymmetric FP/FN cost rather than raw accuracy"""
    rng = np.random.default_rng(404)
    n = 2000
    n_pos = 40
    y = np.array([1] * n_pos + [0] * (n - n_pos), dtype=np.int64)
    logits = np.where(y == 1, rng.normal(-0.4, 1.4, size=n), rng.normal(-4.5, 1.2, size=n))
    probs = sigmoid(logits)

    t_picked = m.pick_best_threshold(y, probs, cost_fp=1.0, cost_fn=20.0)
    pred = (probs >= t_picked).astype(np.int64)
    fp = float(np.sum((y == 0) & (pred == 1)))
    fn = float(np.sum((y == 1) & (pred == 0)))
    cost_picked = 1.0 * fp + 20.0 * fn
    recall = float(np.mean(pred[y == 1] == 1))

    # Compare against optimal cost on grid
    grid = np.linspace(0.01, 0.99, 99)
    costs = [
        float(np.sum((y == 0) & (probs >= t))) + 20.0 * float(np.sum((y == 1) & (probs < t)))
        for t in grid
    ]
    min_cost = min(costs)
    assert cost_picked <= min_cost * 1.05 + 1e-6, (
        f"picked threshold {t_picked:.2f} gave cost ${cost_picked:.0f} vs optimal ${min_cost:.0f} (accuracy trap!)"
    )
    assert recall > 0.60, f"expected >60% fraud recall under 20:1 cost asymmetry, got {100 * recall:.1f}%"
