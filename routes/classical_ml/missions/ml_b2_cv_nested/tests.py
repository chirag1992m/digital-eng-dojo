import numpy as np


def test_stratified_kfold_proportions(m):
    """stratified_kfold_indices preserves exact class proportions and covers every sample once"""
    y = np.array([0] * 90 + [1] * 10)
    splits = m.stratified_kfold_indices(y, k=5, seed=3)
    assert len(splits) == 5
    seen = []
    for tr, va in splits:
        assert len(np.intersect1d(tr, va)) == 0, "train and val must be disjoint"
        assert len(tr) + len(va) == len(y)
        assert int(np.sum(y[va] == 1)) == 2, f"expected 2 positives per fold, got {int(np.sum(y[va] == 1))}"
        assert int(np.sum(y[va] == 0)) == 18
        seen.extend(va.tolist())
    assert sorted(seen) == list(range(len(y))), "validation folds must partition 0..n-1"


def test_stratified_kfold_multiclass_and_seed(m):
    """stratified_kfold_indices handles 3 classes with unequal remainders deterministically"""
    y = np.array([0] * 17 + [1] * 11 + [2] * 7)
    s1 = m.stratified_kfold_indices(y, k=4, seed=9)
    s2 = m.stratified_kfold_indices(y, k=4, seed=9)
    for (tr1, va1), (tr2, va2) in zip(s1, s2):
        assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
        assert abs(len(va1) - len(y) / 4) <= 1.0
        for cls in (0, 1, 2):
            cnt = int(np.sum(y[va1] == cls))
            expected = int(np.sum(y == cls)) / 4.0
            assert abs(cnt - expected) <= 1.0


def test_group_kfold_no_leakage(m):
    """group_kfold_indices never puts the same group in both train and validation"""
    groups = np.concatenate([np.full(size, g) for g, size in enumerate([12, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 1])])
    splits = m.group_kfold_indices(groups, k=5)
    assert len(splits) == 5
    seen = []
    sizes = []
    for tr, va in splits:
        assert len(va) > 0 and len(tr) > 0
        assert set(groups[tr]).isdisjoint(set(groups[va])), "group leaked across train and validation!"
        assert len(tr) + len(va) == len(groups)
        seen.extend(va.tolist())
        sizes.append(len(va))
    assert sorted(seen) == list(range(len(groups)))
    assert max(sizes) - min(sizes) <= 4, f"folds unbalanced: {sizes}"


def test_walk_forward_strict_order(m):
    """walk_forward_splits produces strictly chronological expanding windows"""
    splits = m.walk_forward_splits(n=60, n_splits=4, min_train=20)
    assert len(splits) == 4
    prev_tr_len = 0
    val_all = []
    for tr, va in splits:
        assert len(tr) >= 20 and len(va) >= 1
        assert int(np.max(tr)) < int(np.min(va)), "future data leaked into training window!"
        assert len(tr) > prev_tr_len, "training window must strictly expand"
        assert np.array_equal(tr, np.arange(0, len(tr)))
        prev_tr_len = len(tr)
        val_all.extend(va.tolist())
    assert val_all == list(range(20, 60)), "validation blocks must cover [min_train, n) contiguously"


def test_nested_cv_selects_signal_and_exposes_optimism(m):
    """nested_cv_evaluate recovers strong signal and stays honest vs optimistic flat CV on noise"""
    rng = np.random.default_rng(12)
    # 1) Clear signal: feature 0 predicts y, features 1..9 are noise
    n = 100
    y = np.array([0] * 50 + [1] * 50)
    X = rng.normal(0.0, 1.0, size=(n, 10))
    X[:, 0] += 3.0 * (2 * y - 1)

    def feat_clf(X_tr, y_tr, X_va, col):
        m0 = float(np.mean(X_tr[y_tr == 0, col]))
        m1 = float(np.mean(X_tr[y_tr == 1, col]))
        thresh = 0.5 * (m0 + m1)
        return (X_va[:, col] >= thresh).astype(np.int64) if m1 >= m0 else (X_va[:, col] <= thresh).astype(np.int64)

    nested, flat, chosen = m.nested_cv_evaluate(X, y, list(range(10)), feat_clf, outer_k=5, inner_k=4, seed=0)
    assert len(chosen) == 5
    assert all(c == 0 for c in chosen), f"expected feature 0 to be chosen in every fold, got {chosen}"
    assert nested > 0.88 and flat > 0.88

    # 2) Pure noise across 5 repeats: flat CV must exceed nested CV on average
    flats, nesteds = [], []
    for rep in range(5):
        Xn = rng.normal(0.0, 1.0, size=(60, 40))
        yn = np.array([0] * 30 + [1] * 30)
        ns, fs, _ = m.nested_cv_evaluate(Xn, yn, list(range(40)), feat_clf, outer_k=5, inner_k=4, seed=rep)
        nesteds.append(ns)
        flats.append(fs)
    assert float(np.mean(flats)) - float(np.mean(nesteds)) > 0.05, (
        f"expected flat CV ({np.mean(flats):.3f}) to overstate pure noise vs nested CV ({np.mean(nesteds):.3f})"
    )
