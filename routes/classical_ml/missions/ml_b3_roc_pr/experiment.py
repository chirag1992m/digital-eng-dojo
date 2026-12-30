import numpy as np
from cml_lab.real import load_bankruptcy
from cml_lab.datasets import make_imbalanced_fraud
from cml_lab.utils import accuracy, sigmoid


def _stratified_half_split(X, y):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    tr = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    te = np.concatenate([pos[len(pos) // 2 :], neg[len(neg) // 2 :]])
    return X[tr], X[te], y[tr], y[te]


def _fit_logistic_irls(X, y, l2=1e-2, steps=12):
    n, d = X.shape
    Xb = np.column_stack([X, np.ones(n, dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    theta[-1] = float(np.log(p0 / (1.0 - p0)))
    reg = np.diag([l2] * d + [1e-6])
    for _ in range(steps):
        p = sigmoid(Xb @ theta)
        grad = (Xb.T @ (p - y)) / n + reg @ theta
        w = np.maximum(p * (1.0 - p), 1e-12)
        H = (Xb.T * w) @ Xb / n + reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-9:
            break
    return theta[:-1], float(theta[-1])


def _subsample_curve(xs, ys, max_pts=70):
    if len(xs) <= max_pts:
        return xs, ys
    idx = np.unique(np.round(np.linspace(0, len(xs) - 1, max_pts)).astype(np.int64))
    return xs[idx], ys[idx]


def _evaluate_rate(m, rate, cost_fp=1.0, cost_fn=20.0):
    X, y = make_imbalanced_fraud(n=4000, pos_rate=rate, seed=42)
    X_tr, X_te, y_tr, y_te = _stratified_half_split(X, y)

    w_a, b_a = _fit_logistic_irls(X_tr, y_tr)
    p_a = sigmoid(X_te @ w_a + b_a)

    # 2-feature coarse model: ~0.92 ROC-AUC yet heavy false alarms at 1% prevalence
    cols_b = [0, 2]
    w_b, b_b = _fit_logistic_irls(X_tr[:, cols_b], y_tr)
    p_b = sigmoid(X_te[:, cols_b] @ w_b + b_b)

    fpr_a, tpr_a, _, auc_a = m.roc_curve_and_auc(y_te, p_a)
    fpr_b, tpr_b, _, auc_b = m.roc_curve_and_auc(y_te, p_b)
    rec_a, prec_a, _, ap_a = m.pr_curve_and_auc(y_te, p_a)
    rec_b, prec_b, _, ap_b = m.pr_curve_and_auc(y_te, p_b)

    # Precision of coarse Model B near 4% FPR
    idx_4pct = int(np.argmin(np.abs(fpr_b - 0.04)))
    thr_4pct = float(np.quantile(p_b[y_te == 0], 0.96))
    pred_4pct = (p_b >= thr_4pct).astype(np.int64)
    tp4 = int(np.sum((y_te == 1) & (pred_4pct == 1)))
    fp4 = int(np.sum((y_te == 0) & (pred_4pct == 1)))
    prec_at_4fpr = tp4 / max(tp4 + fp4, 1)

    t_opt = m.bayes_optimal_threshold(cost_fp, cost_fn)

    def _cost_and_metrics(probs, t):
        yp = (probs >= t).astype(np.int64)
        tp = int(np.sum((y_te == 1) & (yp == 1)))
        fp = int(np.sum((y_te == 0) & (yp == 1)))
        fn = int(np.sum((y_te == 1) & (yp == 0)))
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        cost = cost_fp * fp + cost_fn * fn
        return accuracy(y_te, yp), f1, m.mcc_score(y_te, yp), cost

    return dict(
        y_te=y_te, p_a=p_a, p_b=p_b,
        fpr_a=fpr_a, tpr_a=tpr_a, auc_a=auc_a,
        fpr_b=fpr_b, tpr_b=tpr_b, auc_b=auc_b,
        rec_a=rec_a, prec_a=prec_a, ap_a=ap_a,
        rec_b=rec_b, prec_b=prec_b, ap_b=ap_b,
        prec_at_4fpr=prec_at_4fpr, tpr_at_4fpr=float(tpr_b[idx_4pct]),
        t_opt=t_opt,
        m_zero=_cost_and_metrics(p_a, 1.01),
        m_05=_cost_and_metrics(p_a, 0.50),
        m_opt=_cost_and_metrics(p_a, t_opt),
    )


def run(m, lab, pos_rate=0.01):
    cost_fp, cost_fn = 1.0, 20.0
    lab.status(f"Evaluating ROC & PR curves at {100 * pos_rate:.1f}% prevalence", 0.25)
    cur = _evaluate_rate(m, pos_rate, cost_fp, cost_fn)
    bench = cur if abs(pos_rate - 0.01) < 1e-12 else _evaluate_rate(m, 0.01, cost_fp, cost_fn)

    # Chart 1: ROC curves (nearly invariant to prevalence)
    lab.chart(
        "roc",
        f"ROC curves at {100 * pos_rate:.1f}% fraud prevalence (prevalence-invariant)",
        "false positive rate (FPR)",
        "true positive rate (TPR)",
    )
    for x, y in zip(*_subsample_curve(cur["fpr_a"], cur["tpr_a"])):
        lab.point("roc", f"6-feat model (AUC={cur['auc_a']:.3f})", float(x), float(y))
    for x, y in zip(*_subsample_curve(cur["fpr_b"], cur["tpr_b"])):
        lab.point("roc", f"2-feat model (AUC={cur['auc_b']:.3f})", float(x), float(y))
    for v in (0.0, 0.5, 1.0):
        lab.point("roc", "Random chance", v, v)

    # Chart 2: Precision-Recall curves (exposes false alarm rate!)
    lab.chart(
        "pr",
        f"Precision-Recall curves at {100 * pos_rate:.1f}% fraud prevalence",
        "recall (TPR)",
        "precision (PPV)",
        ref={"y": pos_rate, "label": f"no-skill baseline ({100 * pos_rate:.1f}%)"},
    )
    for x, y in zip(*_subsample_curve(cur["rec_a"], cur["prec_a"])):
        lab.point("pr", f"6-feat model (AP={cur['ap_a']:.3f})", float(x), float(y))
    for x, y in zip(*_subsample_curve(cur["rec_b"], cur["prec_b"])):
        lab.point("pr", f"2-feat model (AP={cur['ap_b']:.3f})", float(x), float(y))

    # Chart 3: Threshold sweep — Accuracy vs F1 vs MCC vs Dollar Cost
    lab.status("Sweeping probability thresholds under 20:1 FN:FP cost asymmetry", 0.65)
    ts = np.r_[np.geomspace(0.005, 0.15, 22), np.linspace(0.18, 0.95, 16)]
    lab.chart(
        "thr_metrics",
        f"Threshold sweep on 6-feature model ({100 * pos_rate:.1f}% prevalence)",
        "probability threshold t",
        "metric value",
    )
    lab.chart(
        "thr_cost",
        f"Expected dollar cost vs threshold (cost_fn = ${cost_fn:.0f}, cost_fp = ${cost_fp:.0f})",
        "probability threshold t",
        "total test cost ($)",
    )
    y_te, p_a = cur["y_te"], cur["p_a"]
    for t in ts:
        yp = (p_a >= t).astype(np.int64)
        tp = int(np.sum((y_te == 1) & (yp == 1)))
        fp = int(np.sum((y_te == 0) & (yp == 1)))
        fn = int(np.sum((y_te == 1) & (yp == 0)))
        acc = accuracy(y_te, yp)
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        mcc = m.mcc_score(y_te, yp)
        cost = cost_fp * fp + cost_fn * fn
        lab.point("thr_metrics", "Accuracy", float(t), acc)
        lab.point("thr_metrics", "F1 score", float(t), f1)
        lab.point("thr_metrics", "MCC", float(t), mcc)
        lab.point("thr_cost", "Total dollar cost ($)", float(t), cost)

    t_opt = cur["t_opt"]
    acc_zero, _, mcc_zero, cost_zero = cur["m_zero"]
    _, _, mcc_05, cost_05 = cur["m_05"]
    _, _, mcc_opt, cost_opt = cur["m_opt"]

    lab.metric("2-feat ROC-AUC vs PR-AUC", cur["auc_b"], "", f"AP = {cur['ap_b']:.3f}, prec@4%FPR = {100 * cur['prec_at_4fpr']:.1f}%")
    lab.metric("6-feat ROC-AUC vs PR-AUC", cur["auc_a"], "", f"AP = {cur['ap_a']:.3f}")
    lab.metric("All-zero Accuracy vs MCC", 100.0 * acc_zero, "%", f"MCC = {mcc_zero:.2f}, cost = ${cost_zero:.0f}")
    lab.metric("Bayes-optimal cutoff cost", cost_opt, "$", f"at t* = {100 * t_opt:.2f}% (vs ${cost_05:.0f} at 50%, MCC = {mcc_opt:.2f})")

    _real_data(m, lab)
    lab.answer("pr_auc_b", bench["ap_b"])
    lab.answer("opt_thresh", 100.0 * bench["t_opt"])

    b_zero_mcc = bench["m_zero"][2]
    b_opt_mcc = bench["m_opt"][2]
    b_cost_05 = bench["m_05"][3]
    b_cost_opt = bench["m_opt"][3]
    ok = (
        bench["auc_b"] > 0.85
        and bench["ap_b"] < 0.55
        and abs(b_zero_mcc) < 1e-12
        and b_opt_mcc > 0.30
        and b_cost_opt < 0.80 * b_cost_05
    )
    lab.goal(
        ok,
        f"At 1% fraud: 2-feat ROC-AUC={bench['auc_b']:.3f} vs AP={bench['ap_b']:.3f}; all-zero MCC={b_zero_mcc:.2f} vs opt MCC={b_opt_mcc:.2f}; cost ${b_cost_opt:.0f} vs ${b_cost_05:.0f} at t=0.50.",
    )


# --- real data ---

def _logit_scores(A, y, C, l2=1e-2, steps=300):
    w, b = np.zeros(A.shape[1]), 0.0
    for _ in range(steps):
        r = sigmoid(A @ w + b) - y
        w -= 0.5 * (A.T @ r / len(y) + l2 * w)
        b -= 0.5 * float(np.mean(r))
    return C @ w + b


def _last_float(result):
    return float(next(v for v in reversed(result) if np.ndim(v) == 0)) if isinstance(result, tuple) else float(result)


def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_bankruptcy()
    mu, sd = X[:4000].mean(axis=0), X[:4000].std(axis=0)
    Z = np.clip((X - mu) / sd, -5.0, 5.0)
    yt = y[4000:]
    s = _logit_scores(Z[:4000], y[:4000], Z[4000:])
    fpr, tpr, auc = m.roc_curve_and_auc(yt, s)[:3]
    ap = _last_float(m.pr_curve_and_auc(yt, s))
    auc = _last_float(m.roc_curve_and_auc(yt, s))
    order = np.argsort(-s)
    hits = np.cumsum(yt[order])
    lab.chart("real_bank", f"Real data: spotting bankrupt companies (2819 test firms, {100 * np.mean(yt):.1f}% fail)", "recall (%)", "precision (%)",
              ref={"y": 100.0 * float(np.mean(yt)), "label": "random ranking"})
    for k in range(5, len(s), 25):
        lab.point("real_bank", "logistic regression", 100.0 * hits[k] / hits[-1], 100.0 * hits[k] / (k + 1))
    lab.metric("Bankruptcy: ROC-AUC", auc, "", f"but average precision is only {ap:.2f}")
