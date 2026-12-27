import numpy as np
from cml_lab.real import load_parkinsons
from cml_lab.datasets import make_grouped_patients
from cml_lab.utils import accuracy, pairwise_sq_dists


def _centroid_subset_clf(X_tr, y_tr, X_va, cols):
    """Fast nearest-centroid classifier restricted to a candidate subset of columns."""
    idx = list(cols)
    sub_tr = X_tr[:, idx]
    sub_va = X_va[:, idx]
    m0 = np.mean(sub_tr[y_tr == 0], axis=0)
    m1 = np.mean(sub_tr[y_tr == 1], axis=0)
    w = m1 - m0
    mid = 0.5 * (m1 + m0)
    return ((sub_va - mid) @ w >= 0.0).astype(np.int64)


def _knn_predict(X_tr, y_tr, X_va, k=3):
    d2 = pairwise_sq_dists(X_va, X_tr)
    nn = np.argpartition(d2, k, axis=1)[:, :k]
    votes = np.mean(y_tr[nn], axis=1)
    return (votes >= 0.5).astype(np.int64)


def _eval_noise_optimism(m, n_candidates, n_repeats=5, n=60):
    flats, nesteds = [], []
    for rep in range(n_repeats):
        rng = np.random.default_rng(100 + rep)
        d = max(40, n_candidates * 2)
        X = rng.normal(0.0, 1.0, size=(n, d))
        y = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int64)
        grid = [tuple(rng.choice(d, size=3, replace=False).tolist()) for _ in range(n_candidates)]
        ns, fs, _ = m.nested_cv_evaluate(X, y, grid, _centroid_subset_clf, outer_k=5, inner_k=4, seed=rep)
        nesteds.append(100.0 * ns)
        flats.append(100.0 * fs)
    return float(np.mean(nesteds)), float(np.mean(flats))


def run(m, lab, n_candidates=25):
    # --- Part A: Selection optimism on 100% pure random noise ---
    lab.status("Measuring flat vs nested CV selection bias on pure random noise", 0.25)
    grid_sizes = [1, 5, 15, 25, 50, 80]
    lab.chart(
        "opt_curve",
        "Flat CV vs Nested CV accuracy on 100% pure random noise (n = 60)",
        "candidate models searched",
        "reported accuracy (%)",
        ref={"y": 50.0, "label": "true accuracy (50%)"},
    )
    results = {}
    for g in grid_sizes:
        ns, fs = _eval_noise_optimism(m, g, n_repeats=5, n=60)
        results[g] = (ns, fs)
        lab.point("opt_curve", "Flat CV (optimistic)", g, fs)
        lab.point("opt_curve", "Nested CV (honest)", g, ns)

    active_nested, active_flat = results[n_candidates] if n_candidates in results else _eval_noise_optimism(m, n_candidates)
    bench_nested, bench_flat = results[25]

    # --- Part B: Random K-fold vs Group K-fold on repeated-visit patients ---
    lab.status("Comparing Random Stratified K-fold vs GroupKFold on patient visits", 0.65)
    Xg, yg, groups = make_grouped_patients(n_groups=60, per_group=6, d=8, seed=42)
    strat_splits = m.stratified_kfold_indices(yg, k=5, seed=42)
    group_splits = m.group_kfold_indices(groups, k=5)

    rand_accs = [accuracy(yg[va], _knn_predict(Xg[tr], yg[tr], Xg[va], k=3)) for tr, va in strat_splits]
    grp_accs = [accuracy(yg[va], _knn_predict(Xg[tr], yg[tr], Xg[va], k=3)) for tr, va in group_splits]
    rand_acc_pct = 100.0 * float(np.mean(rand_accs))
    grp_acc_pct = 100.0 * float(np.mean(grp_accs))
    group_gap = rand_acc_pct - grp_acc_pct

    # --- Part C: Walk-forward chronological check on drifting time series ---
    lab.status("Verifying chronological walk-forward splits on drifting series", 0.88)
    rng_ts = np.random.default_rng(77)
    n_ts = 120
    t_idx = np.arange(n_ts, dtype=np.float64)
    # Slow regime shift across time
    X_ts = rng_ts.normal(0.0, 1.0, size=(n_ts, 2))
    drift = np.where(t_idx < 75, 1.0, -1.0)
    y_ts = (drift * X_ts[:, 0] + rng_ts.normal(0.0, 0.4, size=n_ts) > 0.0).astype(np.int64)
    wf_splits = m.walk_forward_splits(n_ts, n_splits=5, min_train=20)
    wf_ok = all(int(np.max(tr)) < int(np.min(va)) and len(tr) >= 20 for tr, va in wf_splits)
    wf_accs = [100.0 * accuracy(y_ts[va], _knn_predict(X_ts[tr], y_ts[tr], X_ts[va], k=5)) for tr, va in wf_splits]

    lab.chart(
        "split_bar",
        "Validation accuracy: leakage vs honest splitting",
        "evaluation setup",
        "accuracy (%)",
        kind="bar",
    )
    lab.bar("split_bar", f"Pure noise (M={n_candidates})", active_flat, "leaky / flat CV")
    lab.bar("split_bar", f"Pure noise (M={n_candidates})", active_nested, "honest nested / group")
    lab.bar("split_bar", "Grouped patients (3-NN)", rand_acc_pct, "leaky / flat CV")
    lab.bar("split_bar", "Grouped patients (3-NN)", grp_acc_pct, "honest nested / group")

    lab.chart(
        "wf_chart",
        "Walk-forward accuracy across chronological folds (regime shift at t = 75)",
        "walk-forward split",
        "validation accuracy (%)",
    )
    for i, acc_v in enumerate(wf_accs, start=1):
        lab.point("wf_chart", "Walk-forward 5-NN", i, acc_v)

    lab.metric(f"Flat CV on noise (M={n_candidates})", active_flat, "%", f"optimism = {active_flat - 50.0:+.1f} pp")
    lab.metric(f"Nested CV on noise (M={n_candidates})", active_nested, "%", "true accuracy = 50.0%")
    lab.metric("Random K-fold (patients)", rand_acc_pct, "%", "patient IDs leak across folds")
    lab.metric("GroupKFold (patients)", grp_acc_pct, "%", f"leakage gap = {group_gap:+.1f} pp")

    _real_data(m, lab)
    lab.answer("flat_noise", bench_flat)
    lab.answer("group_gap", group_gap)

    ok = (
        (bench_flat - bench_nested >= 5.0)
        and (abs(bench_nested - 50.0) <= 6.0)
        and (group_gap >= 10.0)
        and wf_ok
    )
    lab.goal(
        ok,
        f"Noise (M=25): flat={bench_flat:.1f}% vs nested={bench_nested:.1f}%; Patients: random={rand_acc_pct:.1f}% vs group={grp_acc_pct:.1f}% (gap {group_gap:.1f} pp); walk-forward chronological={wf_ok}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y, groups = load_parkinsons()

    def score(folds):
        pred = np.zeros(len(y))
        for tr, te in folds:
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
            D = pairwise_sq_dists((X[te] - mu) / sd, (X[tr] - mu) / sd)
            pred[te] = y[tr][np.argmin(D, axis=1)]
        return 100.0 * accuracy(y, pred)

    by_row = float(np.mean([score(m.stratified_kfold_indices(y, 5, seed=s)) for s in range(5)]))
    by_person = score(m.group_kfold_indices(groups, 5))
    base = 100.0 * float(np.mean(y))
    lab.chart("real_park", "Real data: Parkinson's from voice, 195 recordings of 32 speakers (1-NN)", "how folds are split", "CV accuracy (%)", kind="bar",
              ref={"y": base, "label": f"always say Parkinson's ({base:.0f}%)"})
    lab.bar("real_park", "split by recording", by_row, "accuracy")
    lab.bar("real_park", "split by speaker", by_person, "accuracy")
    lab.metric("Parkinson's voice: accuracy by speaker", by_person, "%", f"splitting by recording claims {by_row:.1f}%")
