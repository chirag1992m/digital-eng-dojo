import numpy as np
from cml_lab.real import load_breast_cancer
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy


def _flip_labels(y, rate, seed=13):
    n = len(y)
    k = int(round(rate * n))
    mask = np.zeros(n, dtype=bool)
    if k > 0:
        rng = np.random.default_rng(seed)
        mask[rng.choice(n, size=k, replace=False)] = True
    return np.where(mask, -y, y), mask


def _staged_trace(m, clf, X_tr, y_tr, X_te, y_te):
    f_tr = np.zeros(len(X_tr), dtype=np.float64)
    f_te = np.zeros(len(X_te), dtype=np.float64)
    a_sum = 0.0
    rounds, tr_errs, te_errs, p10_m, med_m = [], [], [], [], []
    n_tot = len(clf.stumps_)
    for idx, ((feat, thresh, pol), alpha) in enumerate(zip(clf.stumps_, clf.alphas_), start=1):
        f_tr += alpha * m.stump_predict(X_tr, feat, thresh, pol)
        f_te += alpha * m.stump_predict(X_te, feat, thresh, pol)
        a_sum += alpha
        if idx in (1, 2, 4, 6, 8, 10, 15, 20) or idx % 5 == 0 or idx == n_tot:
            rounds.append(idx)
            tr_errs.append(100.0 * (1.0 - accuracy(y_tr, np.where(f_tr >= 0.0, 1, -1))))
            te_errs.append(100.0 * (1.0 - accuracy(y_te, np.where(f_te >= 0.0, 1, -1))))
            margins = (y_tr * f_tr) / max(a_sum, 1e-12)
            p10_m.append(float(np.quantile(margins, 0.10)))
            med_m.append(float(np.median(margins)))
    return rounds, tr_errs, te_errs, p10_m, med_m


def run(m, lab, label_noise=0.0):
    X_tr, y_tr0 = make_two_moons(n=260, noise=0.06, seed=7)
    X_te, y_te0 = make_two_moons(n=360, noise=0.06, seed=42)
    y_tr_clean = np.where(y_tr0 == 1, 1, -1)
    y_te = np.where(y_te0 == 1, 1, -1)

    lab.status("Boosting 100 stumps on clean two-moons", 0.25)
    clf_clean = m.AdaBoostClassifier(n_estimators=100).fit(X_tr, y_tr_clean)
    r_c, tr_c, te_c, p10_c, med_c = _staged_trace(m, clf_clean, X_tr, y_tr_clean, X_te, y_te)

    lab.status("Stress-testing AdaBoost under 12% random label flips", 0.6)
    y_tr_12, flip12 = _flip_labels(y_tr_clean, 0.12, seed=13)
    clf_12 = m.AdaBoostClassifier(n_estimators=100).fit(X_tr, y_tr_12)
    r_12, _, te_12, _, _ = _staged_trace(m, clf_12, X_tr, y_tr_12, X_te, y_te)

    active_label = "0% label flips (clean)"
    r_act, tr_act, te_act = r_c, tr_c, te_c
    if label_noise > 0.0:
        y_tr_k, flip_k = _flip_labels(y_tr_clean, label_noise, seed=13)
        clf_k = m.AdaBoostClassifier(n_estimators=100).fit(X_tr, y_tr_k)
        r_act, tr_act, te_act, _, _ = _staged_trace(m, clf_k, X_tr, y_tr_k, X_te, y_te)
        active_label = f"{int(round(100 * label_noise))}% label flips"
    else:
        clf_k, flip_k = clf_12, flip12

    lab.chart(
        "err_rounds",
        f"Boosting trajectory: train vs clean test error ({active_label})",
        "boosting round M",
        "classification error (%)",
    )
    for r, tr_e, te_e in zip(r_c, tr_c, te_c):
        lab.point("err_rounds", "clean train error", r, tr_e)
        lab.point("err_rounds", "clean test error", r, te_e)
    if label_noise > 0.0:
        for r, te_e in zip(r_act, te_act):
            lab.point("err_rounds", f"test error ({active_label})", r, te_e)
    else:
        for r, te_e in zip(r_12, te_12):
            lab.point("err_rounds", "test error (12% flipped train)", r, te_e)

    lab.chart(
        "margins_rounds",
        "Normalized training margins keep climbing after 0% train error (clean data)",
        "boosting round M",
        "normalized margin y F(x) / sum(alpha)",
    )
    for r, p10, med in zip(r_c, p10_c, med_c):
        lab.point("margins_rounds", "median training margin", r, med)
        lab.point("margins_rounds", "10th-percentile training margin", r, p10)

    lab.status("Measuring weight concentration on mislabeled rows", 0.88)
    clean_test_acc = 100.0 * accuracy(y_te, clf_clean.predict(X_te))
    noisy12_test_acc = 100.0 * accuracy(y_te, clf_12.predict(X_te))
    w_ratio_12 = float(np.mean(clf_12.final_weights_[flip12]) / np.mean(clf_12.final_weights_[~flip12]))
    stump1_acc = 100.0 - te_c[0]

    lab.chart("noise_bar", "Clean test accuracy: 1 stump vs 100-round clean vs 12% label flips", "regime", "clean test accuracy (%)", kind="bar")
    lab.bar("noise_bar", "Single stump", stump1_acc, "accuracy")
    lab.bar("noise_bar", "AdaBoost (0% flips)", clean_test_acc, "accuracy")
    lab.bar("noise_bar", "AdaBoost (12% flips)", noisy12_test_acc, "accuracy")
    if label_noise > 0.0:
        knob_acc = 100.0 * accuracy(y_te, clf_k.predict(X_te))
        lab.bar("noise_bar", f"AdaBoost ({active_label})", knob_acc, "accuracy")

    idx10 = r_c.index(10)
    p10_at_10 = p10_c[idx10]
    p10_at_100 = p10_c[-1]

    lab.metric("Clean 100-round test acc", clean_test_acc, "%", f"single stump = {stump1_acc:.1f}%")
    lab.metric("10th-pct margin (M=100)", p10_at_100, "", f"up from {p10_at_10:+.3f} at M=10")
    lab.metric("12%-flip test acc", noisy12_test_acc, "%", f"{noisy12_test_acc - clean_test_acc:+.1f} pp vs clean")
    lab.metric("Flipped-point weight", w_ratio_12, "x", "mean weight vs clean train rows")

    _real_data(m, lab)
    lab.answer("clean_acc", clean_test_acc)
    lab.answer("noisy_acc", noisy12_test_acc)

    ok = clean_test_acc > 94.0 and p10_at_100 > p10_at_10 and w_ratio_12 > 2.0
    lab.goal(
        ok,
        f"Clean test acc={clean_test_acc:.1f}% (>94%), 10th-pct margin {p10_at_10:+.3f} -> {p10_at_100:+.3f}, "
        f"12% flipped points carry {w_ratio_12:.1f}x (>2x) clean sample weight.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_breast_cancer()
    s = 2 * y - 1
    lab.chart("real_wdbc", "Real data: breast cancer diagnosis from decision stumps (250 training tumours, 319 test)", "boosting rounds", "accuracy (%)", logx=True)
    out = {}
    for M in (1, 3, 10, 30, 60):
        clf = m.AdaBoostClassifier(n_estimators=M).fit(X[:250], s[:250])
        out[M] = 100.0 * accuracy(s[250:], clf.predict(X[250:]))
        lab.point("real_wdbc", "train", M, 100.0 * accuracy(s[:250], clf.predict(X[:250])))
        lab.point("real_wdbc", "test", M, out[M])
    lab.metric("Breast cancer: 60-stump accuracy", out[60], "%", f"one stump {out[1]:.1f}%")
