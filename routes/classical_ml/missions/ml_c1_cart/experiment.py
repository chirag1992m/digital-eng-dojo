import numpy as np
from cml_lab.real import load_wine
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy


def _eval_sweep(m, noise):
    X_tr, y_tr = make_two_moons(n=360, noise=noise, seed=7)
    X_te, y_te = make_two_moons(n=360, noise=noise, seed=42)
    alphas = [0.0, 0.001, 0.0025, 0.005, 0.008, 0.012, 0.018, 0.025, 0.04, 0.07, 0.12]
    rows = []
    for a in alphas:
        clf = m.DecisionTreeClassifier(max_depth=12, min_samples_leaf=1, ccp_alpha=a).fit(X_tr, y_tr)
        rows.append(dict(
            alpha=a,
            train_acc=100.0 * accuracy(y_tr, clf.predict(X_tr)),
            test_acc=100.0 * accuracy(y_te, clf.predict(X_te)),
            leaves=clf.n_leaves(),
        ))
    shallow = m.DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, ccp_alpha=0.0).fit(X_tr, y_tr)
    shallow_res = dict(
        train_acc=100.0 * accuracy(y_tr, shallow.predict(X_tr)),
        test_acc=100.0 * accuracy(y_te, shallow.predict(X_te)),
        leaves=shallow.n_leaves(),
    )
    return rows, shallow_res


def run(m, lab, noise=0.25):
    lab.status("Sweeping cost-complexity pruning alpha on noisy two-moons", 0.3)
    rows, shallow = _eval_sweep(m, noise)

    lab.chart(
        "acc_alpha",
        f"Train vs test accuracy across ccp_alpha (noise = {noise})",
        "cost-complexity parameter ccp_alpha",
        "accuracy (%)",
    )
    lab.chart(
        "leaves_alpha",
        "Tree complexity (leaf count) vs ccp_alpha",
        "cost-complexity parameter ccp_alpha",
        "number of leaves",
    )
    for r in rows:
        lab.point("acc_alpha", "train accuracy", r["alpha"], r["train_acc"])
        lab.point("acc_alpha", "test accuracy", r["alpha"], r["test_acc"])
        lab.point("leaves_alpha", "leaf count", r["alpha"], r["leaves"])

    unpruned = rows[0]
    best_pruned = max(rows[1:], key=lambda r: (r["test_acc"], -r["leaves"]))
    leaf_cut = 100.0 * (1.0 - best_pruned["leaves"] / max(1, unpruned["leaves"]))

    lab.status("Comparing unpruned, pruned, and shallow trees", 0.8)
    lab.chart("cmp_bar", "Unpruned vs cost-complexity pruned vs depth-3 tree", "model", "accuracy (%)", kind="bar")
    for label, rec in [
        (f"Unpruned ({unpruned['leaves']} leaves)", unpruned),
        (f"Pruned α={best_pruned['alpha']} ({best_pruned['leaves']} leaves)", best_pruned),
        (f"Depth-3 ({shallow['leaves']} leaves)", shallow),
    ]:
        lab.bar("cmp_bar", label, rec["train_acc"], "train")
        lab.bar("cmp_bar", label, rec["test_acc"], "test")

    lab.metric("Unpruned train acc", unpruned["train_acc"], "%", f"depth=12, {unpruned['leaves']} leaves")
    lab.metric("Unpruned test acc", unpruned["test_acc"], "%", f"gap = {unpruned['train_acc'] - unpruned['test_acc']:.1f} pp")
    lab.metric("Pruned test acc", best_pruned["test_acc"], "%", f"ccp_alpha={best_pruned['alpha']}, {best_pruned['leaves']} leaves")
    lab.metric("Leaf count reduction", leaf_cut, "%", f"{unpruned['leaves']} -> {best_pruned['leaves']} leaves")

    _real_data(m, lab)
    lab.answer("unpruned_train", unpruned["train_acc"])
    lab.answer("leaf_cut", leaf_cut)

    if abs(noise - 0.25) < 1e-9:
        b_unp, b_pr = unpruned, best_pruned
    else:
        b_rows, _ = _eval_sweep(m, 0.25)
        b_unp = b_rows[0]
        b_pr = max(b_rows[1:], key=lambda r: (r["test_acc"], -r["leaves"]))
    b_cut = 100.0 * (1.0 - b_pr["leaves"] / max(1, b_unp["leaves"]))
    ok = b_unp["train_acc"] >= 97.0 and b_cut > 60.0 and b_pr["test_acc"] > b_unp["test_acc"]
    lab.goal(
        ok,
        f"At noise=0.25: unpruned train={b_unp['train_acc']:.1f}% ({b_unp['leaves']} leaves, test={b_unp['test_acc']:.1f}%), "
        f"pruned test={b_pr['test_acc']:.1f}% ({b_pr['leaves']} leaves, {b_cut:.1f}% fewer leaves).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    X, q, _ = load_wine(3000, color="white")
    y = (q >= 6).astype(np.int64)
    lab.chart("real_wine", "Real data: is a white wine rated 6 or better? (600 training wines, 2400 test)", "ccp_alpha", "accuracy (%)")
    out = {}
    for a in (0.0, 0.001, 0.002, 0.003, 0.004, 0.006, 0.01, 0.02, 0.04):
        t = m.DecisionTreeClassifier(max_depth=12, min_samples_leaf=1, ccp_alpha=a).fit(X[:600], y[:600])
        out[a] = (t.n_leaves(), 100.0 * accuracy(y[600:], t.predict(X[600:])))
        lab.point("real_wine", "train", a, 100.0 * accuracy(y[:600], t.predict(X[:600])))
        lab.point("real_wine", "test", a, out[a][1])
    lab.metric("White wine: unpruned test accuracy", out[0.0][1], "%", f"{out[0.0][0]} leaves; the {out[0.02][0]}-leaf tree gets {out[0.02][1]:.1f}%")
