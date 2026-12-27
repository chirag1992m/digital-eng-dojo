META = dict(
    act=2, n=3, year=2015, title="Imbalanced metrics: ROC, PR & thresholds", tag="ROC-AUC, PR-AUC, MCC & cost-optimal cutoff",
    minutes=20, concepts=["roc_pr"], models="",
    brief="""
When only **1%** of transactions are fraudulent, predicting **"never fraud"** gives **99.0% accuracy**. Even worse, **ROC-AUC** can look deceptively strong (**~0.94**) because a modest 4% false-positive rate still swamps true positives 5-to-1 when negatives outnumber positives 99-to-1.

Implement four core classification evaluation & decision-making tools in pure NumPy:

1. `roc_curve_and_auc(y_true, scores)` — tie-aware ROC curve `(fpr, tpr, thresholds, auc)` integrated via exact trapezoidal rule.
2. `pr_curve_and_auc(y_true, scores)` — tie-aware Precision-Recall curve `(recall, precision, thresholds, ap)` with step-wise Average Precision.
3. `mcc_score(y_true, y_pred)` — Matthews Correlation Coefficient in `[-1, 1]` that scores a trivial all-zero classifier `0.0` instead of `99%`.
4. `bayes_optimal_threshold(cost_fp, cost_fn)` — exact cost-minimizing probability threshold $t^* = \\frac{C_{\\text{FP}}}{C_{\\text{FP}} + C_{\\text{FN}}}$.
""",
    refs=[],
    reads=[
        dict(t="Google ML Crash Course — Classification: ROC and AUC", u="https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc"),
        dict(t="MLU-Explain — ROC & AUC", u="https://mlu-explain.github.io/roc-auc/"),
        dict(t="MLU-Explain — Precision-Recall", u="https://mlu-explain.github.io/precision-recall/"),
        dict(t="Saito & Rehmsmeier (2015) — The Precision-Recall Plot Is More Informative than the ROC Plot on Imbalanced Datasets", u="https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432"),
    ],
    hints=[
        "`roc_curve_and_auc`: sort by `-scores` with `kind='mergesort'`, compute cumulative `tps` and `fps`, keep only the last index of each distinct score (`np.where(np.diff(s_s) != 0)[0]` plus `n - 1`), prepend `(0, 0)` with threshold `np.inf`, and integrate with `sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1]))`.",
        "`pr_curve_and_auc`: at the same distinct score indices, `prec = tp / (tp + fp)` and `rec = tp / n_pos`. Step-wise Average Precision is `sum((rec - rec_prev) * prec)` where `rec_prev = [0, rec[:-1]]`.",
        "`mcc_score`: count `tp, tn, fp, fn` as float64 so products never overflow; return `0.0` if `(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn) == 0`. For `bayes_optimal_threshold`, equate expected cost of predicting positive `(1 - p) * cost_fp` and negative `p * cost_fn`.",
    ],
    predict=[
        dict(id="pr_auc_b", q="At **1% fraud rate**, the 2-feature detector achieves **~0.94 ROC-AUC**. What is its **Precision-Recall AUC (AP)**?", lo=0.0, hi=1.0, step=0.02, start=0.80, tol=0.14, unit=""),
        dict(id="opt_thresh", q="If a missed fraud costs **20x** a false alert (`cost_fn = 20, cost_fp = 1`), what is the **Bayes-optimal probability threshold** (%) that minimizes expected dollar cost?", lo=1.0, hi=60.0, step=0.5, start=50.0, tol=4.0, unit="%"),
    ],
    knobs=[dict(id="pos_rate", label="True positive prevalence", options=[0.01, 0.05, 0.25], default=0.01)],
    goal="At 1% prevalence, the 2-feature model shows high ROC-AUC (>0.85) yet low PR-AUC (<0.55), all-zero MCC is 0.0 while tuned MCC > 0.30, and Bayes-optimal thresholding cuts dollar cost by ≥20% vs cutoff 0.50.",
    debrief="""
**1. Why ROC-AUC hides false alarms on rare events.** ROC plots `TPR = TP / P` against `FPR = FP / N`. Because `FPR` divides by all `N` negatives, it is **invariant to class prevalence**. At 1% fraud, a 4% FPR flags ~80 innocent customers for every ~15 frauds caught—leaving **>80% of alerts as false alarms**—even though the ROC curve looks almost identical to a balanced dataset! **Precision** (`TP / (TP + FP)`) directly tracks the alert false-alarm burden, so **PR-AUC (AP)** drops dramatically at 1% prevalence and separates the 6-feature model from the 2-feature model far more clearly.

**2. Try the `pos_rate` knob.** Raise prevalence from `0.01` to `0.25`: **ROC-AUC barely moves**, whereas **PR-AUC leaps** from ~0.44 to ~0.85 because positives are no longer outnumbered 99-to-1.

**3. Thresholding is a business decision, not `0.50`.** Equating expected cost of flagging `(1 - p) * C_FP` vs ignoring `p * C_FN` yields $t^* = C_{\\text{FP}} / (C_{\\text{FP}} + C_{\\text{FN}})$. At `20:1` cost asymmetry, $t^* = 1/21 = 4.76\\%$, slashing total dollar cost dramatically compared to the default `50%` cutoff while **MCC** cleanly rewards balanced true-positive / false-positive control (and scores all-zero predictions `0.00`).

**On real data.** On 2,819 real companies, 3.3% of which failed, logistic regression reaches a ROC-AUC of **0.93** but an average precision of only **0.38**. Catching 70% of the failures means roughly 7 in 10 alarms are false.""",
)
