import numpy as np
from cml_lab.utils import rmse


class _MemorizerModel:
    """Returns exact y_tr for seen rows and global mean for unseen rows (catches OOF leakage!)."""

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64).copy()
        self.y_ = np.asarray(y, dtype=np.float64).copy()
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.full(len(X), self.mean_, dtype=np.float64)
        for i, row in enumerate(X):
            dists = np.sum((self.X_ - row) ** 2, axis=1)
            j = int(np.argmin(dists))
            if dists[j] < 1e-12:
                out[i] = self.y_[j]
        return out


class _ColLinearModel:
    """Fits a 1-D linear model on a single specified column."""

    def __init__(self, col):
        self.col = col

    def fit(self, X, y):
        x = X[:, self.col]
        xm, ym = float(np.mean(x)), float(np.mean(y))
        denom = float(np.sum((x - xm) ** 2)) + 1e-12
        self.slope_ = float(np.sum((x - xm) * (y - ym)) / denom)
        self.intercept_ = ym - self.slope_ * xm
        return self

    def predict(self, X):
        return self.slope_ * X[:, self.col] + self.intercept_


def test_oof_zero_leakage(m):
    """build_oof_meta_features never predicts a row using a model trained on that row"""
    rng = np.random.default_rng(4)
    X = rng.normal(0.0, 1.0, size=(60, 3))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0.0, 0.5, size=60)
    Z_oof, full_models = m.build_oof_meta_features(X, y, [_MemorizerModel], k_folds=5, seed=0)
    assert Z_oof.shape == (60, 1)
    assert len(full_models) == 1
    # Because every row is strictly held out, _MemorizerModel must output fold means (NOT exact y!)
    err_oof = rmse(y, Z_oof[:, 0])
    err_full = rmse(y, full_models[0].predict(X))
    assert err_oof > 1.0, f"OOF predictions leaked training targets! RMSE was {err_oof:.4f}"
    assert err_full < 1e-10, "fitted_full_models must be fit on all training rows"


def test_fit_stacking_meta_ridge_and_intercept(m):
    """fit_stacking_meta recovers exact Ridge weights with unpenalized intercept"""
    rng = np.random.default_rng(11)
    Z = rng.normal(5.0, 2.0, size=(120, 3))
    y = 0.6 * Z[:, 0] + 0.4 * Z[:, 1] + 0.0 * Z[:, 2] + 3.0
    w0, b0 = m.fit_stacking_meta(Z, y, reg_lambda=0.0)
    assert np.allclose(w0, [0.6, 0.4, 0.0], atol=1e-6), f"expected [0.6, 0.4, 0.0], got {w0}"
    assert abs(b0 - 3.0) < 1e-5, f"expected unpenalized intercept 3.0, got {b0}"
    w_reg, b_reg = m.fit_stacking_meta(Z, y, reg_lambda=500.0)
    assert float(np.linalg.norm(w_reg)) < float(np.linalg.norm(w0)), "larger reg_lambda must shrink ||meta_w||"
    # Even under heavy L2 shrinkage, mean prediction matches mean(y) because intercept is unpenalized
    pred_mean = float(np.mean(Z @ w_reg + b_reg))
    assert abs(pred_mean - float(np.mean(y))) < 1e-9, "unpenalized intercept must preserve training mean"


def test_stacking_combines_complementary_learners(m):
    """end-to-end stacking combines two orthogonal single-feature learners to beat both dramatically"""
    rng = np.random.default_rng(19)
    X_tr = rng.normal(0.0, 1.0, size=(200, 2))
    y_tr = 3.0 * X_tr[:, 0] - 2.5 * X_tr[:, 1] + 1.0 + rng.normal(0.0, 0.2, size=200)
    X_te = rng.normal(0.0, 1.0, size=(100, 2))
    y_te = 3.0 * X_te[:, 0] - 2.5 * X_te[:, 1] + 1.0

    factories = [lambda: _ColLinearModel(0), lambda: _ColLinearModel(1)]
    Z_oof, full = m.build_oof_meta_features(X_tr, y_tr, factories, k_folds=5, seed=0)
    w, b = m.fit_stacking_meta(Z_oof, y_tr, reg_lambda=0.1)
    preds = m.stacking_predict(X_te, full, w, b)
    r0 = rmse(y_te, full[0].predict(X_te))
    r1 = rmse(y_te, full[1].predict(X_te))
    r_stack = rmse(y_te, preds)
    assert r_stack < 0.35 and r_stack < min(r0, r1) * 0.2, f"stacking failed to combine complementary models: {r_stack:.3f} vs ({r0:.3f}, {r1:.3f})"
