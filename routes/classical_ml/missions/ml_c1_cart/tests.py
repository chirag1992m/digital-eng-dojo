import time
import numpy as np
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy


def test_gini_and_entropy_values(m):
    """gini_impurity and entropy_impurity match exact analytical formulas"""
    assert m.gini_impurity([]) == 0.0
    assert m.entropy_impurity([]) == 0.0
    assert abs(m.gini_impurity([1, 1, 1])) < 1e-12
    assert abs(m.entropy_impurity([1, 1, 1])) < 1e-12
    assert abs(m.gini_impurity([0, 0, 1, 1]) - 0.5) < 1e-12
    assert abs(m.entropy_impurity([0, 0, 1, 1]) - 1.0) < 1e-12
    assert abs(m.gini_impurity([0, 1, 2]) - (2.0 / 3.0)) < 1e-12
    assert abs(m.entropy_impurity([0, 1, 2, 3]) - 2.0) < 1e-12


def test_best_split_exact_ties_and_multiclass(m):
    """best_split_classification finds exact threshold, respects ties and min_samples_leaf"""
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]])
    y = np.array([0, 0, 1, 1])
    feat, thresh, gain = m.best_split_classification(X, y, criterion="gini")
    assert feat == 0 and abs(thresh - 2.5) < 1e-10 and abs(gain - 0.5) < 1e-10

    feat_e, thresh_e, gain_e = m.best_split_classification(X, y, criterion="entropy")
    assert feat_e == 0 and abs(thresh_e - 2.5) < 1e-10 and abs(gain_e - 1.0) < 1e-10

    # Tied feature values must not be split apart
    X_tie = np.array([[1.0], [1.0], [1.0], [2.0]])
    y_tie = np.array([0, 1, 0, 1])
    f_t, th_t, g_t = m.best_split_classification(X_tie, y_tie, min_samples_leaf=2)
    assert f_t is None and g_t == 0.0, "must not split tied values or violate min_samples_leaf"

    # 3-class split
    X3 = np.array([[0.0], [1.0], [5.0], [6.0], [7.0], [8.0]])
    y3 = np.array([0, 0, 1, 1, 2, 2])
    f3, th3, g3 = m.best_split_classification(X3, y3, criterion="gini")
    assert f3 == 0 and g3 > 0.3, f"expected strong 3-class split, got gain={g3}"
    assert abs(th3 - 3.0) < 1e-10 or abs(th3 - 6.5) < 1e-10


def test_best_split_vectorized_speed(m):
    """best_split_classification runs in O(d n log n) on 1,500 rows"""
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(1500, 4))
    y = (X[:, 2] > 0.35).astype(np.int64)
    t0 = time.perf_counter()
    feat, thresh, gain = m.best_split_classification(X, y, criterion="gini")
    dt = time.perf_counter() - t0
    assert feat == 2 and abs(thresh - 0.35) < 0.03 and gain > 0.44
    assert dt < 0.6, f"split scan took {dt:.2f}s on n=1500 — use sorted cumsum, not an O(n^2) loop!"


def test_cart_fit_predict_proba(m):
    """DecisionTreeClassifier fits nonlinear two-moons data with calibrated leaf probabilities"""
    X, y = make_two_moons(n=200, noise=0.15, seed=3)
    clf = m.DecisionTreeClassifier(max_depth=8, min_samples_leaf=1, ccp_alpha=0.0).fit(X, y)
    proba = clf.predict_proba(X)
    preds = clf.predict(X)
    assert proba.shape == (200, 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-12)
    assert accuracy(y, preds) > 0.96, f"depth-8 tree should fit training moons, got {accuracy(y, preds):.3f}"

    stump0 = m.DecisionTreeClassifier(max_depth=0).fit(X, y)
    assert stump0.n_leaves() == 1


def test_cost_complexity_pruning_monotonic(m):
    """ccp_alpha prunes weakest links monotonically and collapses to 1 leaf at large alpha"""
    X, y = make_two_moons(n=260, noise=0.25, seed=5)
    alphas = [0.0, 0.005, 0.02, 0.08, 1.0]
    leaves = []
    for a in alphas:
        tree = m.DecisionTreeClassifier(max_depth=12, min_samples_leaf=1, ccp_alpha=a).fit(X, y)
        leaves.append(tree.n_leaves())
    for i in range(len(leaves) - 1):
        assert leaves[i] >= leaves[i + 1], f"leaf counts must be non-increasing with ccp_alpha, got {leaves}"
    assert leaves[0] > 18, f"expected rich unpruned tree on noisy data, got {leaves[0]} leaves"
    assert leaves[-1] == 1, f"large ccp_alpha=1.0 must prune to 1 leaf, got {leaves[-1]}"
    assert leaves[2] < 0.5 * leaves[0], f"ccp_alpha=0.02 should cut leaves by >50%, got {leaves}"
