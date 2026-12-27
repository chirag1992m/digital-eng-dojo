import numpy as np


def test_gaussian_nb_high_dim_no_underflow(m):
    """GaussianNB predicts accurately and never underflows in 200 dimensions"""
    rng = np.random.default_rng(40)
    d = 200
    X0 = rng.normal(0.0, 1.0, size=(80, d))
    X1 = rng.normal(0.4, 1.0, size=(80, d))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(80, dtype=np.int64), np.ones(80, dtype=np.int64)])
    clf = m.GaussianNB().fit(X, y)
    lp = clf.predict_log_proba(X)
    p = clf.predict_proba(X)
    assert lp.shape == (160, 2)
    assert np.all(np.isfinite(lp)), "GaussianNB log-probabilities underflowed in 200D"
    assert np.allclose(np.sum(p, axis=1), 1.0, atol=1e-9), "GaussianNB probabilities do not sum to 1"
    assert float(np.mean(clf.predict(X) == y)) > 0.95


def test_lda_beats_nb_on_correlated_features(m):
    """LDA exploits feature correlation where GaussianNB's diagonal assumption struggles"""
    rng = np.random.default_rng(41)
    cov = np.array([[2.0, 1.85], [1.85, 2.0]])
    L = np.linalg.cholesky(cov)
    X0 = rng.normal(0.0, 1.0, size=(200, 2)) @ L.T + np.array([-0.8, 0.0])
    X1 = rng.normal(0.0, 1.0, size=(200, 2)) @ L.T + np.array([0.8, 0.0])
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(200, dtype=np.int64), np.ones(200, dtype=np.int64)])

    nb = m.GaussianNB().fit(X, y)
    lda = m.LDA(reg=1e-4).fit(X, y)
    acc_nb = float(np.mean(nb.predict(X) == y))
    acc_lda = float(np.mean(lda.predict(X) == y))
    p_lda = lda.predict_proba(X)
    assert np.all(np.isfinite(p_lda)) and np.allclose(np.sum(p_lda, axis=1), 1.0, atol=1e-9)
    assert acc_lda > 0.88, f"LDA should reach >88% on correlated shared-cov data, got {100 * acc_lda:.1f}%"
    assert acc_lda > acc_nb + 0.10, f"LDA ({100 * acc_lda:.1f}%) should beat NB ({100 * acc_nb:.1f}%) by >10 pp"


def test_qda_solves_crossed_ellipses(m):
    """QDA captures curved quadratic boundaries when classes share the same mean"""
    rng = np.random.default_rng(42)
    c0 = np.array([[3.5, 2.8], [2.8, 2.5]])
    c1 = np.array([[3.5, -2.8], [-2.8, 2.5]])
    X0 = rng.normal(0.0, 1.0, size=(250, 2)) @ np.linalg.cholesky(c0).T
    X1 = rng.normal(0.0, 1.0, size=(250, 2)) @ np.linalg.cholesky(c1).T
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(250, dtype=np.int64), np.ones(250, dtype=np.int64)])

    lda = m.LDA(reg=1e-4).fit(X, y)
    qda = m.QDA(reg=1e-4).fit(X, y)
    acc_lda = float(np.mean(lda.predict(X) == y))
    acc_qda = float(np.mean(qda.predict(X) == y))
    p_qda = qda.predict_proba(X)
    assert np.all(np.isfinite(p_qda)) and np.allclose(np.sum(p_qda, axis=1), 1.0, atol=1e-9)
    assert acc_qda > 0.84, f"QDA should exceed 84% on crossed ellipses, got {100 * acc_qda:.1f}%"
    assert acc_qda > acc_lda + 0.25, f"QDA ({100 * acc_qda:.1f}%) should crush LDA ({100 * acc_lda:.1f}%)"


def test_multiclass_prior_sensitivity(m):
    """All three generative classifiers handle 3 classes and respect imbalanced class priors"""
    rng = np.random.default_rng(43)
    X0 = rng.normal([-2.5, 0.0], 0.8, size=(120, 2))
    X1 = rng.normal([0.0, 2.5], 0.8, size=(60, 2))
    X2 = rng.normal([2.5, 0.0], 0.8, size=(60, 2))
    X = np.vstack([X0, X1, X2])
    y = np.concatenate([np.zeros(120, dtype=np.int64), np.ones(60, dtype=np.int64), np.full(60, 2, dtype=np.int64)])
    for Cls in (m.GaussianNB, m.LDA, m.QDA):
        clf = Cls().fit(X, y)
        p = clf.predict_proba(X)
        assert p.shape == (240, 3)
        assert np.allclose(np.sum(p, axis=1), 1.0, atol=1e-9)
        assert float(np.mean(clf.predict(X) == y)) > 0.92, f"{Cls.__name__} failed 3-class blobs"
