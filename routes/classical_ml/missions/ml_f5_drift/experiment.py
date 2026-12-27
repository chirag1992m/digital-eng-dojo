import numpy as np
from cml_lab.real import load_bike
from cml_lab.utils import rmse

NAMES = ["temp", "atemp", "hum", "windspeed"]


def _design(B, i):
    hour = (B["hr"][i][:, None] == np.arange(24)).astype(np.float64)
    wd = B["workingday"][i][:, None]
    return np.column_stack([hour, hour * wd, B["temp"][i], B["temp"][i] ** 2, B["hum"][i], B["windspeed"][i]])


def _detect(m, A, C):
    mu, sd = A.mean(axis=0), A.std(axis=0)
    Za, Zc = (A - mu) / sd, (C - mu) / sd
    return dict(
        psi=max(m.population_stability_index(A[:, j], C[:, j]) for j in range(A.shape[1])),
        ks=max(m.two_sample_ks(A[:, j], C[:, j]) for j in range(A.shape[1])),
        mmd=m.rbf_mmd_sq(Za[:400], Zc[:400], gamma=0.25),
        auc=m.adversarial_validation_auc(A, C, seed=0),
    )


def run(m, lab, shift_type="mean_shift"):
    B = load_bike()
    W = np.column_stack([B[n] for n in NAMES])
    month = (12 * B["yr"] + B["mnth"]).astype(int)  # 1 = Jan 2011 ... 24 = Dec 2012
    rng = np.random.default_rng(0)
    pick = lambda q, n=600: rng.permutation(np.flatnonzero(q))[:n]
    spring = (month >= 4) & (month <= 6)

    lab.status("Building three kinds of change from real weather rows", 0.15)
    s = pick(spring, 1200)
    ref = W[s[:600]]
    shuffled = W[s[600:]].copy()
    shuffled[:, 1] = rng.permutation(shuffled[:, 1])
    cases = {"no_shift": W[s[600:]], "mean_shift": W[pick((month >= 7) & (month <= 9))], "corr_shift": shuffled}
    label = {"no_shift": "same months, random split", "mean_shift": "Jul-Sep instead of Apr-Jun", "corr_shift": "one sensor column shuffled"}
    res = {c: _detect(m, ref, X) for c, X in cases.items()}

    lab.chart("detect", "Real data: four drift detectors on DC weather, reference = Apr-Jun 2011", "what changed", "score (PSI, KS and AUC on their own scales)", kind="bar")
    for c in cases:
        for key, name in (("psi", "PSI (worst column)"), ("ks", "KS (worst column)"), ("auc", "adversarial AUC")):
            lab.bar("detect", label[c], res[c][key], name)
    lab.chart("mmd", "Real data: squared MMD on all four weather columns together", "what changed", "MMD²", kind="bar")
    for c in cases:
        lab.bar("mmd", label[c], res[c]["mmd"], "MMD²")
    lab.chart("scatter", f"Real data: temperature vs 'feels like' temperature ({label[shift_type]})", "temp (scaled)", "atemp (scaled)", kind="scatter")
    for name, X in (("reference", ref), ("current", cases[shift_type])):
        for a, b in X[:150, :2]:
            lab.point("scatter", name, float(a), float(b))

    lab.status("Watching a deployed model month by month", 0.6)
    y = np.sqrt(B["cnt"])
    idx = np.flatnonzero(spring)
    hold = (idx // 24) % 5 == 0  # hold out every fifth day of the training quarter
    A = _design(B, idx[~hold])
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ y[idx[~hold]])
    base = rmse(y[idx[hold]], _design(B, idx[hold]) @ w)
    lab.chart("months", "Real data: rental model trained on Apr-Jun 2011, then left alone", "month (1 = Jan 2011, 24 = Dec 2012)", "test RMSE of √rentals", ref={"y": base, "label": f"held-out days, Apr-Jun 2011 ({base:.2f})"})
    lab.chart("psi_months", "Real data: PSI of temperature against Apr-Jun 2011", "month (1 = Jan 2011, 24 = Dec 2012)", "PSI", ref={"y": 0.2, "label": "usual alarm level"})
    err, psi_t = {}, {}
    for t in range(7, 25):
        i = np.flatnonzero(month == t)
        err[t] = rmse(y[i], _design(B, i) @ w)
        psi_t[t] = m.population_stability_index(W[spring, 0], W[i, 0])
        lab.point("months", "unchanged model", t, err[t])
        lab.point("psi_months", "temperature", t, psi_t[t])
    later = np.flatnonzero((month >= 16) & (month <= 18))
    e_later = rmse(y[later], _design(B, later) @ w)
    psi_later = max(m.population_stability_index(W[spring, j], W[later, j]) for j in range(4))
    bias = float(np.mean(y[later] ** 2) / np.mean(y[idx] ** 2))

    r = res[shift_type]
    lab.metric(f"Adversarial AUC ({shift_type})", r["auc"], "", f"no shift {res['no_shift']['auc']:.2f}, 0.5 = cannot tell apart")
    lab.metric(f"Worst-column PSI ({shift_type})", r["psi"], "", f"KS = {r['ks']:.3f}, MMD² = {r['mmd']:.4f} (no shift {res['no_shift']['mmd']:.4f})")
    lab.metric("Same months a year later: RMSE", e_later, "", f"{base:.2f} on held-out 2011 days; rentals grew {bias:.2f}x")
    lab.metric("Same months a year later: worst weather PSI", psi_later, "", f"July-September 2011 = {res['mean_shift']['psi']:.2f}")

    lab.answer("err_ratio", e_later / base)
    lab.answer("corr_auc", res["corr_shift"]["auc"])
    ok = res["corr_shift"]["auc"] > 0.75 and res["corr_shift"]["psi"] < 0.2 and res["mean_shift"]["psi"] > 0.5 and abs(res["no_shift"]["auc"] - 0.5) < 0.08
    lab.goal(ok, f"Shuffled column: PSI {res['corr_shift']['psi']:.2f} but AUC {res['corr_shift']['auc']:.2f}; summer: PSI {res['mean_shift']['psi']:.2f}; no shift: AUC {res['no_shift']['auc']:.2f}.")
