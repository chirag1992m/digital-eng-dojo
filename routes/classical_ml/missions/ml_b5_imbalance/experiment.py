import numpy as np
from cml_lab.real import load_bankruptcy
from cml_lab.datasets import make_imbalanced_fraud
from cml_lab.utils import binary_log_loss, roc_auc_exact, sigmoid, standardize_apply, standardize_fit


def _stratified_half_split(X, y):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    tr = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    te = np.concatenate([pos[len(pos) // 2 :], neg[len(neg) // 2 :]])
    return X[tr], X[te], y[tr], y[te]


def _eval_strategy(y_true, probs, thresh, cost_fp, cost_fn):
    yp = (probs >= thresh).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (yp == 1)))
    fp = int(np.sum((y_true == 0) & (yp == 1)))
    fn = int(np.sum((y_true == 1) & (yp == 0)))
    recall = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    cost = float(cost_fp * fp + cost_fn * fn)
    brier = float(np.mean((probs - y_true) ** 2))
    return dict(
        cost=cost,
        recall=100.0 * recall,
        prec=100.0 * prec,
        mean_prob=100.0 * float(np.mean(probs)),
        brier=brier,
        logloss=binary_log_loss(y_true, probs),
        auc=roc_auc_exact(y_true, probs),
    )


def run(m, lab, cost_fn=15):
    cost_fp = 1.0
    cost_fn_val = float(cost_fn)
    lab.status("Preparing 2%-positive fraud train/test splits", 0.15)
    X, y = make_imbalanced_fraud(n=4000, pos_rate=0.02, seed=42)
    X_tr, X_te, y_tr, y_te = _stratified_half_split(X, y)
    mean, std = standardize_fit(X_tr)
    X_tr_s = standardize_apply(X_tr, mean, std)
    X_te_s = standardize_apply(X_te, mean, std)

    pi_true = float(np.mean(y_tr))
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    pos_weight_50 = n_neg / max(n_pos, 1)

    lab.status("Fitting plain, 50/50 weighted, and 50/50 SMOTE logistic models", 0.45)
    w_plain, b_plain = m.weighted_logistic_fit(X_tr_s, y_tr, pos_weight=1.0, l2=1e-2, lr=0.4, steps=600)
    p_plain = sigmoid(X_te_s @ w_plain + b_plain)

    w_wt, b_wt = m.weighted_logistic_fit(X_tr_s, y_tr, pos_weight=pos_weight_50, l2=1e-2, lr=0.4, steps=600)
    p_wt_raw = sigmoid(X_te_s @ w_wt + b_wt)
    p_wt_cal = m.recalibrate_prior_shift(p_wt_raw, pi_train=0.5, pi_true=pi_true)

    X_sm, y_sm = m.smote_oversample(X_tr_s, y_tr, k=5, target_ratio=0.5, seed=42)
    pi_sm = float(np.mean(y_sm))
    w_sm, b_sm = m.weighted_logistic_fit(X_sm, y_sm, pos_weight=1.0, l2=1e-2, lr=0.4, steps=600)
    p_sm_raw = sigmoid(X_te_s @ w_sm + b_sm)
    p_sm_cal = m.recalibrate_prior_shift(p_sm_raw, pi_train=pi_sm, pi_true=pi_true)

    lab.status("Evaluating cost, recall, and probability calibration across strategies", 0.78)
    t_opt = cost_fp / (cost_fp + cost_fn_val)
    s_plain_05 = _eval_strategy(y_te, p_plain, 0.50, cost_fp, cost_fn_val)
    s_plain_opt = _eval_strategy(y_te, p_plain, t_opt, cost_fp, cost_fn_val)
    s_wt_raw = _eval_strategy(y_te, p_wt_raw, 0.50, cost_fp, cost_fn_val)
    s_wt_cal = _eval_strategy(y_te, p_wt_cal, t_opt, cost_fp, cost_fn_val)
    s_sm_cal = _eval_strategy(y_te, p_sm_cal, t_opt, cost_fp, cost_fn_val)

    # Chart 1: Total dollar cost by strategy
    lab.chart(
        "cost_bar",
        f"Total fraud cost by strategy (cost_fn = ${cost_fn_val:.0f}, cost_fp = $1, 2% fraud)",
        "strategy",
        "total test cost ($)",
        kind="bar",
    )
    for label, st in (
        ("Plain (t=0.50)", s_plain_05),
        (f"Plain (t*={t_opt:.3f})", s_plain_opt),
        ("50/50 Wt (raw t=0.50)", s_wt_raw),
        ("50/50 Wt + Prior Shift", s_wt_cal),
        ("SMOTE + Prior Shift", s_sm_cal),
    ):
        lab.bar("cost_bar", label, st["cost"], "test cost ($)")

    # Chart 2: Mean predicted probability vs true 2.0% base rate
    lab.chart(
        "prob_bar",
        "Mean predicted fraud probability vs true 2.0% prevalence",
        "model",
        "mean predicted probability (%)",
        kind="bar",
        ref={"y": 100.0 * pi_true, "label": "true prevalence (2.0%)"},
    )
    lab.bar("prob_bar", "Plain logistic", s_plain_05["mean_prob"], "calibrated")
    lab.bar("prob_bar", "50/50 Weighted (raw)", s_wt_raw["mean_prob"], "distorted!")
    lab.bar("prob_bar", "50/50 SMOTE (raw)", 100.0 * float(np.mean(p_sm_raw)), "distorted!")
    lab.bar("prob_bar", "Weighted + Prior Shift", s_wt_cal["mean_prob"], "calibrated")
    lab.bar("prob_bar", "SMOTE + Prior Shift", s_sm_cal["mean_prob"], "calibrated")

    # Chart 3: Cost vs cost_fn curve showing how Bayes threshold adapts automatically
    lab.chart(
        "cost_sweep",
        "Expected test cost across FN cost ratios (plain t=0.50 vs Bayes t* vs prior-corrected)",
        "missed fraud cost (cost_fn)",
        "total test cost ($)",
    )
    for cfn in (2.0, 5.0, 10.0, 15.0, 25.0, 40.0):
        tk = cost_fp / (cost_fp + cfn)
        lab.point("cost_sweep", "Plain (fixed t=0.50)", cfn, _eval_strategy(y_te, p_plain, 0.50, cost_fp, cfn)["cost"])
        lab.point("cost_sweep", "Plain (Bayes t*)", cfn, _eval_strategy(y_te, p_plain, tk, cost_fp, cfn)["cost"])
        lab.point("cost_sweep", "50/50 Wt + Prior Shift (t*)", cfn, _eval_strategy(y_te, p_wt_cal, tk, cost_fp, cfn)["cost"])

    # Benchmark metrics at default cost_fn = 15
    t_bench = 1.0 / 16.0
    b_plain_05 = _eval_strategy(y_te, p_plain, 0.50, 1.0, 15.0)
    b_plain_opt = _eval_strategy(y_te, p_plain, t_bench, 1.0, 15.0)
    b_wt_cal = _eval_strategy(y_te, p_wt_cal, t_bench, 1.0, 15.0)
    cost_drop_pct = 100.0 * (b_plain_05["cost"] - b_plain_opt["cost"]) / max(b_plain_05["cost"], 1e-9)

    lab.metric("Plain (t=0.50) cost", s_plain_05["cost"], "$", f"recall = {s_plain_05['recall']:.1f}%, mean p = {s_plain_05['mean_prob']:.2f}%")
    lab.metric(f"Plain (t*={100 * t_opt:.1f}%) cost", s_plain_opt["cost"], "$", f"recall = {s_plain_opt['recall']:.1f}%, drop = {100 * (s_plain_05['cost'] - s_plain_opt['cost']) / max(s_plain_05['cost'], 1):.1f}%")
    lab.metric("50/50 Weighted mean prob", s_wt_raw["mean_prob"], "%", f"distorted vs 2.0% true (Brier={s_wt_raw['brier']:.4f})")
    lab.metric("Weighted + Prior Shift", s_wt_cal["mean_prob"], "%", f"cost = ${s_wt_cal['cost']:.0f}, Brier = {s_wt_cal['brier']:.4f}")

    _real_data(m, lab)
    lab.answer("mean_prob_wt", s_wt_raw["mean_prob"])
    lab.answer("cost_drop", cost_drop_pct)

    smote_ok = abs(pi_sm - 0.5) < 0.02 and len(X_sm) > len(X_tr_s)
    ok = (
        b_plain_opt["cost"] < 0.80 * b_plain_05["cost"]
        and s_wt_raw["mean_prob"] > 4.0 * (100.0 * pi_true)
        and abs(s_wt_cal["mean_prob"] - 100.0 * pi_true) < 1.5
        and b_wt_cal["cost"] < 0.85 * b_plain_05["cost"]
        and smote_ok
    )
    lab.goal(
        ok,
        f"At cost_fn=15: Bayes cutoff cuts cost {cost_drop_pct:.1f}% (${b_plain_05['cost']:.0f}->${b_plain_opt['cost']:.0f}); 50/50 mean prob {s_wt_raw['mean_prob']:.1f}% restored to {s_wt_cal['mean_prob']:.2f}% (true 2.0%); SMOTE ratio={pi_sm:.2f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_bankruptcy()
    mu, sd = X[:4000].mean(axis=0), X[:4000].std(axis=0)
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    ya, yt = y[:4000], y[4000:]
    r = 1.0 / float(np.mean(ya)) - 1.0
    probs = {}
    for name, pw in (("plain", 1.0), (f"class-weighted ({r:.0f}x)", r)):
        w, b = m.weighted_logistic_fit(Z[:4000], ya, pos_weight=pw, l2=1e-2, lr=0.5, steps=300)[:2]
        probs[name] = sigmoid(Z[4000:] @ w + b)
    plain, wt = probs.values()
    probs["weighted, then recalibrated"] = m.recalibrate_prior_shift(wt, 0.5, float(np.mean(ya)))
    lab.chart("real_bank", "Real data: bankruptcy cost at each cutoff (missed failure = 10, false alarm = 1)", "decision threshold", "total cost", logx=True)
    best = {}
    for name, p in probs.items():
        for t in (0.02, 0.04, 0.0625, 0.09, 0.15, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9):
            cost = 10.0 * np.sum((p < t) & (yt == 1)) + np.sum((p >= t) & (yt == 0))
            lab.point("real_bank", name, t, float(cost))
            best[name, t] = float(cost)
    lab.metric("Bankruptcy: plain model cost", best["plain", 0.09], "", f"at the cost-optimal 0.09 cutoff; the default 0.5 costs {best['plain', 0.5]:.0f}")
    lab.metric("Bankruptcy: mean weighted probability", 100.0 * float(np.mean(wt)), "%", f"true rate {100 * np.mean(yt):.1f}%")
