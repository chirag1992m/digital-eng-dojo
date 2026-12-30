import numpy as np


def build_oof_meta_features(X, y, base_models, k_folds=5, seed=0):
    """Generate leak-free out-of-fold meta-features and full-data base models."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(X)
    m_count = len(base_models)
    k = int(k_folds)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)

    Z_oof = np.empty((n, m_count), dtype=np.float64)
    for f_idx in range(k):
        val_idx = folds[f_idx]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != f_idx])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val = X[val_idx]
        for j, factory in enumerate(base_models):
            model = factory()
            model.fit(X_tr, y_tr)
            Z_oof[val_idx, j] = np.asarray(model.predict(X_val), dtype=np.float64)

    fitted_full_models = []
    for factory in base_models:
        model = factory()
        model.fit(X, y)
        fitted_full_models.append(model)

    return Z_oof, fitted_full_models


def fit_stacking_meta(Z_oof, y, reg_lambda=1.0):
    """Fit an L2-regularized Ridge meta-learner with unpenalized intercept on out-of-fold predictions."""
    Z = np.asarray(Z_oof, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_mean = np.mean(Z, axis=0)
    y_mean = float(np.mean(y_arr))
    Zc = Z - z_mean
    yc = y_arr - y_mean
    m_count = Z.shape[1]
    lam = max(float(reg_lambda), 1e-10)
    A = Zc.T @ Zc + lam * np.eye(m_count, dtype=np.float64)
    meta_w = np.linalg.solve(A, Zc.T @ yc)
    meta_b = float(y_mean - np.dot(z_mean, meta_w))
    return meta_w, meta_b


def stacking_predict(X_test, fitted_full_models, meta_w, meta_b):
    """Predict on X_test by combining fitted_full_models with (meta_w, meta_b)."""
    X_te = np.asarray(X_test, dtype=np.float64)
    Z_test = np.column_stack([
        np.asarray(model.predict(X_te), dtype=np.float64)
        for model in fitted_full_models
    ])
    return Z_test @ np.asarray(meta_w, dtype=np.float64) + float(meta_b)
