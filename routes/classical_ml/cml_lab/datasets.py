"""Deterministic synthetic ML datasets for Classical Machine Learning experiments."""
import numpy as np


def make_regression_data(n=300, d=10, n_informative=4, noise=1.0, collinear=0.0, seed=0):
    rng = np.random.default_rng(seed)
    if collinear > 0.0:
        cov = np.full((d, d), collinear, dtype=np.float64)
        np.fill_diagonal(cov, 1.0)
        L = np.linalg.cholesky(cov)
        X = rng.normal(0.0, 1.0, size=(n, d)) @ L.T
    else:
        X = rng.normal(0.0, 1.0, size=(n, d))
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:n_informative] = rng.choice([-1.0, 1.0], size=n_informative) * rng.uniform(1.5, 3.5, size=n_informative)
    b_true = 2.5
    y = X @ w_true + b_true + rng.normal(0.0, noise, size=n)
    return X, y, w_true, b_true


def make_two_moons(n=300, noise=0.14, seed=0):
    rng = np.random.default_rng(seed)
    n0 = n // 2
    n1 = n - n0
    t0 = rng.uniform(0.0, np.pi, size=n0)
    t1 = rng.uniform(0.0, np.pi, size=n1)
    x0 = np.column_stack([np.cos(t0), np.sin(t0)])
    x1 = np.column_stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)])
    X = np.vstack([x0, x1]) + rng.normal(0.0, noise, size=(n, 2))
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_concentric_circles(n=300, noise=0.08, factor=0.45, seed=0):
    rng = np.random.default_rng(seed)
    n0 = n // 2
    n1 = n - n0
    t0 = rng.uniform(0.0, 2.0 * np.pi, size=n0)
    t1 = rng.uniform(0.0, 2.0 * np.pi, size=n1)
    x0 = np.column_stack([np.cos(t0), np.sin(t0)])
    x1 = factor * np.column_stack([np.cos(t1), np.sin(t1)])
    X = np.vstack([x0, x1]) + rng.normal(0.0, noise, size=(n, 2))
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_imbalanced_fraud(n=3000, pos_rate=0.02, seed=0):
    """Imbalanced binary fraud dataset with overlapping signal features and realistic base rate."""
    rng = np.random.default_rng(seed)
    n_pos = max(10, int(round(n * pos_rate)))
    n_neg = n - n_pos
    X_neg = rng.normal(0.0, 1.0, size=(n_neg, 6))
    shift = np.array([1.8, -1.5, 1.2, 0.8, 0.0, 0.0])
    X_pos = rng.normal(shift, 1.15, size=(n_pos, 6))
    X = np.vstack([X_neg, X_pos])
    y = np.concatenate([np.zeros(n_neg, dtype=np.int64), np.ones(n_pos, dtype=np.int64)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_friedman1(n=450, d=10, noise=1.0, seed=0):
    """Friedman (1991) nonlinear tabular benchmark: 10 sin(pi x0 x1) + 20 (x2-0.5)^2 + 10 x3 + 5 x4."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, max(d, 5)))
    y = (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
        + rng.normal(0.0, noise, size=n)
    )
    return X, y


def make_grouped_patients(n_groups=60, per_group=6, d=8, seed=0):
    """Repeated visits per patient where patient-specific fingerprint leaks across random K-fold splits."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per_group)
    patient_latent = rng.normal(0.0, 1.8, size=(n_groups, d))
    patient_label = (patient_latent[:, 0] + 0.6 * patient_latent[:, 1] > 0.0).astype(np.int64)
    # Within-patient visit variation is small so random splitting memorizes patient identity
    X = patient_latent[groups] + rng.normal(0.0, 0.25, size=(n_groups * per_group, d))
    # True generalizable signal is weaker than patient-ID memorization
    logits = 0.55 * X[:, 0] + 0.4 * X[:, 1] + rng.normal(0.0, 0.9, size=len(groups))
    y = (logits > 0.0).astype(np.int64)
    # Mix patient-level persistence into labels
    flip = rng.random(len(groups)) < 0.75
    y = np.where(flip, patient_label[groups], y)
    return X, y, groups


def make_anisotropic_clusters(n=360, seed=0):
    """Three parallel elongated Gaussian clusters that break isotropic k-Means."""
    rng = np.random.default_rng(seed)
    per = n // 3
    A = np.array([[1.4, 0.9], [-0.5, 0.45]], dtype=np.float64)
    centers = [np.array([-2.2, 2.2]), np.array([0.0, 0.0]), np.array([2.2, -2.2])]
    xs, ys = [], []
    for k, c in enumerate(centers):
        pts = rng.normal(0.0, 1.0, size=(per, 2)) @ A.T + c
        xs.append(pts)
        ys.append(np.full(per, k, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def make_ltr_queries(n_queries=60, docs_per_query=12, d=6, seed=0):
    """Synthetic Learning-to-Rank dataset with graded relevance labels {0, 1, 2, 3}."""
    rng = np.random.default_rng(seed)
    w_true = np.array([2.2, 1.5, -1.3, 0.9, 0.4, 0.0], dtype=np.float64)[:d]
    queries = []
    for _ in range(n_queries):
        X = rng.normal(0.0, 1.0, size=(docs_per_query, d))
        latent = X @ w_true + rng.normal(0.0, 0.55, size=docs_per_query)
        q25, q60, q85 = np.quantile(latent, [0.35, 0.65, 0.85])
        rel = np.zeros(docs_per_query, dtype=np.int64)
        rel[latent > q25] = 1
        rel[latent > q60] = 2
        rel[latent > q85] = 3
        queries.append((X, rel))
    return queries
