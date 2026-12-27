import numpy as np
from cml_lab.real import load_breast_cancer
from cml_lab.utils import roc_auc_exact, pr_auc_exact


def _make_bimodal_anomaly_data(seed=17):
    rng = np.random.default_rng(seed)
    # Cluster 1: tight high-density cluster at (-4, 0)
    tight = rng.normal([-4.0, 0.0], 0.22, size=(200, 2))
    # Cluster 2: wide low-density cluster at (+4, 0)
    wide = rng.normal([4.0, 0.0], 1.60, size=(200, 2))
    # Global outliers far outside both clusters
    angles_g = np.linspace(0.15, 2.0 * np.pi - 0.15, 15, endpoint=False)
    radii_g = rng.uniform(9.5, 11.5, size=15)
    global_out = np.column_stack([radii_g * np.cos(angles_g), radii_g * np.sin(angles_g)])
    # Local fringe anomalies sitting at radius ~1.25 around the tight cluster
    angles_l = np.linspace(0.0, 2.0 * np.pi, 15, endpoint=False) + 0.1
    radii_l = rng.uniform(1.20, 1.45, size=15)
    local_out = np.column_stack([-4.0 + radii_l * np.cos(angles_l), radii_l * np.sin(angles_l)])

    X = np.vstack([tight, wide, global_out, local_out])
    # 0 = normal, 1 = global outlier, 2 = local fringe anomaly
    kind = np.concatenate([
        np.zeros(400, dtype=np.int64),
        np.ones(15, dtype=np.int64),
        np.full(15, 2, dtype=np.int64),
    ])
    return X, kind


def _subset_metrics(scores, kind, anomaly_mask):
    normal_mask = kind == 0
    keep = normal_mask | anomaly_mask
    y_bin = anomaly_mask[keep].astype(np.int64)
    s = scores[keep]
    return float(roc_auc_exact(y_bin, s)), float(pr_auc_exact(y_bin, s))


def run(m, lab, n_trees=50):
    n_trees = int(n_trees)
    X, kind = _make_bimodal_anomaly_data(seed=17)
    y_all = (kind > 0).astype(np.int64)

    lab.status("Scoring bimodal multi-density dataset with Mahalanobis & LOF", 0.25)
    mean = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False)
    s_mahal = m.mahalanobis_distance(X, mean, cov)
    s_lof = m.local_outlier_factor(X, k=15)

    lab.status(f"Growing Isolation Forest ({n_trees} trees, max_samples=128)", 0.55)
    iso = m.IsolationForest(n_trees=n_trees, max_samples=128, seed=42).fit(X)
    s_iso = iso.score(X)
    h_iso = iso.average_path_length(X)

    # Scatter map of the multi-density scene
    lab.chart("scene", "Multi-density bimodal dataset: tight cluster, wide cluster & 2 anomaly regimes", "x1", "x2", kind="scatter")
    for pt in X[kind == 0][::2]:
        lab.point("scene", "normal (tight + wide)", float(pt[0]), float(pt[1]))
    for pt in X[kind == 1]:
        lab.point("scene", "global outlier", float(pt[0]), float(pt[1]))
    for pt in X[kind == 2]:
        lab.point("scene", "local fringe anomaly", float(pt[0]), float(pt[1]))

    # Compute ROC-AUC and PR-AUC across Global, Local Fringe, and Overall
    detectors = [("Mahalanobis", s_mahal), (f"IsolationForest ({n_trees})", s_iso), ("LOF (k=15)", s_lof)]
    results = {}
    for name, sc in detectors:
        g_roc, g_pr = _subset_metrics(sc, kind, kind == 1)
        l_roc, l_pr = _subset_metrics(sc, kind, kind == 2)
        a_roc, a_pr = float(roc_auc_exact(y_all, sc)), float(pr_auc_exact(y_all, sc))
        results[name] = (g_roc, l_roc, a_roc, g_pr, l_pr, a_pr)

    lab.chart("roc_cmp", "ROC-AUC by anomaly regime: global vs local fringe vs overall", "detector", "ROC-AUC", kind="bar")
    for name, (g_roc, l_roc, a_roc, _, _, _) in results.items():
        lab.bar("roc_cmp", name, g_roc, "Global outliers")
        lab.bar("roc_cmp", name, l_roc, "Local fringe anomalies")
        lab.bar("roc_cmp", name, a_roc, "All anomalies")

    lab.chart("pr_cmp", "PR-AUC (Average Precision) across anomaly regimes", "detector", "PR-AUC", kind="bar")
    for name, (_, _, _, g_pr, l_pr, a_pr) in results.items():
        lab.bar("pr_cmp", name, g_pr, "Global outliers")
        lab.bar("pr_cmp", name, l_pr, "Local fringe anomalies")
        lab.bar("pr_cmp", name, a_pr, "All anomalies")

    lab.status("Checking Isolation Forest convergence vs ensemble size", 0.85)
    lab.chart("trees", "Isolation Forest ROC-AUC vs number of trees", "n_trees", "ROC-AUC")
    for nt in [5, 10, 25, 50, 80, 120]:
        sc_nt = m.IsolationForest(n_trees=nt, max_samples=128, seed=42).fit(X).score(X)
        g_r, _ = _subset_metrics(sc_nt, kind, kind == 1)
        a_r = float(roc_auc_exact(y_all, sc_nt))
        lab.point("trees", "Global outliers ROC-AUC", nt, g_r)
        lab.point("trees", "Overall ROC-AUC", nt, a_r)

    mahal_g, mahal_l, mahal_a, _, _, mahal_pra = results["Mahalanobis"]
    iso_g, iso_l, iso_a, _, _, iso_pra = results[f"IsolationForest ({n_trees})"]
    lof_g, lof_l, lof_a, _, _, lof_pra = results["LOF (k=15)"]

    # Fixed 50-tree benchmark for goal stability regardless of knob
    if n_trees == 50:
        bench_iso_g = iso_g
    else:
        sc_50 = m.IsolationForest(n_trees=50, max_samples=128, seed=42).fit(X).score(X)
        bench_iso_g, _ = _subset_metrics(sc_50, kind, kind == 1)

    lab.metric("Mahalanobis local ROC-AUC", mahal_l, "", f"overall ROC {mahal_a:.3f} / PR {mahal_pra:.3f}")
    lab.metric("IsolationForest global AUC", iso_g, "", f"mean path: normal {np.mean(h_iso[kind == 0]):.2f} vs global {np.mean(h_iso[kind == 1]):.2f}")
    lab.metric("LOF local fringe ROC-AUC", lof_l, "", f"overall ROC {lof_a:.3f} / PR {lof_pra:.3f}")
    lab.metric("LOF vs Mahalanobis lift", lof_a - mahal_a, "ROC-AUC", f"PR-AUC lift = {lof_pra - mahal_pra:+.3f}")

    _real_data(m, lab)
    lab.answer("mahal_local_auc", mahal_l)
    lab.answer("lof_local_auc", lof_l)

    ok = bench_iso_g > 0.95 and lof_l > 0.95 and (lof_a - mahal_a) > 0.15
    lab.goal(
        ok,
        f"IsolationForest global ROC-AUC = {bench_iso_g:.3f} (>0.95), LOF local ROC-AUC = {lof_l:.3f} (>0.95), LOF−Mahalanobis overall lift = {lof_a - mahal_a:+.3f} (>0.15).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, y = load_breast_cancer()
    i = np.r_[np.where(y == 0)[0], np.where(y == 1)[0][:20]]
    Z = (X[i] - X[i].mean(axis=0)) / X[i].std(axis=0)
    t = y[i]
    scores = {
        "Mahalanobis": m.mahalanobis_distance(Z, Z.mean(axis=0), np.cov(Z.T)),
        "IsolationForest": m.IsolationForest(n_trees=50, seed=0).fit(Z).score(Z),
        "LOF (k=15)": m.local_outlier_factor(Z, k=15),
    }
    lab.chart("real_wdbc", "Real data: finding 20 malignant tumours among 357 benign ones, no labels used", "detector", "score", kind="bar")
    auc = {}
    for name, s in scores.items():
        auc[name] = roc_auc_exact(t, s)
        lab.bar("real_wdbc", name, auc[name], "ROC-AUC")
        lab.bar("real_wdbc", name, pr_auc_exact(t, s), "PR-AUC")
    lab.metric("Tumours: IsolationForest ROC-AUC", auc["IsolationForest"], "", f"LOF {auc['LOF (k=15)']:.2f}, Mahalanobis {auc['Mahalanobis']:.2f}")
