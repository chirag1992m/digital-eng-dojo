import math
import numpy as np


def stump_predict(X, feature, threshold, polarity):
    """Apply a decision stump: returns -polarity where X[:, feature] <= threshold, else +polarity."""
    X = np.asarray(X, dtype=np.float64)
    return np.where(X[:, feature] <= threshold, -int(polarity), int(polarity)).astype(np.int64)


def weighted_stump_fit(X, y_pm1, sample_weights):
    """Find the best decision stump (feature, threshold, polarity, weighted_error) in O(d * n log n).
    Convention (matching stump_predict):
      - polarity = +1 predicts -1 for x_j <= threshold and +1 for x_j > threshold.
      - polarity = -1 predicts +1 for x_j <= threshold and -1 for x_j > threshold.
    Uses sorted cumulative weights per feature; never splits between tied feature values.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.where(np.asarray(y_pm1) > 0, 1.0, -1.0)
    w = np.asarray(sample_weights, dtype=np.float64)
    w = w / float(np.sum(w))
    n, d = X.shape

    w_pos_tot = float(np.sum(w[y > 0.0]))
    w_neg_tot = 1.0 - w_pos_tot

    best_feat = 0
    best_thresh = float(X[0, 0]) - 1.0
    best_pol = 1 if w_neg_tot <= w_pos_tot else -1
    best_err = min(w_neg_tot, w_pos_tot)

    for j in range(d):
        col = X[:, j]
        order = np.argsort(col, kind="mergesort")
        xs = col[order]
        ys = y[order]
        ws = w[order]

        valid = xs[1:] > xs[:-1] + 1e-12
        if not np.any(valid):
            continue

        cum_pos = np.cumsum(ws * (ys > 0.0))[:-1]
        cum_neg = np.cumsum(ws * (ys < 0.0))[:-1]
        err_pos = cum_pos + (w_neg_tot - cum_neg)

        v_idx = np.flatnonzero(valid)
        ep = err_pos[v_idx]
        en = 1.0 - ep

        ip = int(np.argmin(ep))
        if float(ep[ip]) < best_err - 1e-12:
            best_err = max(0.0, float(ep[ip]))
            best_feat = j
            vpos = int(v_idx[ip])
            best_thresh = float(0.5 * (xs[vpos] + xs[vpos + 1]))
            best_pol = 1

        ineg = int(np.argmin(en))
        if float(en[ineg]) < best_err - 1e-12:
            best_err = max(0.0, float(en[ineg]))
            best_feat = j
            vpos = int(v_idx[ineg])
            best_thresh = float(0.5 * (xs[vpos] + xs[vpos + 1]))
            best_pol = -1

    return int(best_feat), float(best_thresh), int(best_pol), float(best_err)


class AdaBoostClassifier:
    """Binary AdaBoost (SAMME / Freund-Schapire) over weighted decision stumps for labels in {-1, +1}."""

    def __init__(self, n_estimators=50):
        self.n_estimators = int(n_estimators)
        self.stumps_ = []
        self.alphas_ = []
        self.errors_ = []
        self.final_weights_ = None

    def fit(self, X, y_pm1):
        """Train up to n_estimators weighted decision stumps with exponential reweighting."""
        X = np.asarray(X, dtype=np.float64)
        y = np.where(np.asarray(y_pm1) > 0, 1.0, -1.0)
        n = len(X)
        w = np.full(n, 1.0 / float(n), dtype=np.float64)

        self.stumps_ = []
        self.alphas_ = []
        self.errors_ = []

        for _ in range(self.n_estimators):
            feat, thresh, pol, eps = weighted_stump_fit(X, y, w)
            if eps >= 0.5 - 1e-12:
                break
            eps_c = float(np.clip(eps, 1e-12, 1.0 - 1e-12))
            alpha = 0.5 * math.log((1.0 - eps_c) / eps_c)
            pred = stump_predict(X, feat, thresh, pol)
            w = w * np.exp(-alpha * y * pred)
            w = w / float(np.sum(w))
            self.stumps_.append((feat, thresh, pol))
            self.alphas_.append(float(alpha))
            self.errors_.append(float(eps))

        self.final_weights_ = w.copy()
        return self

    def decision_function(self, X):
        """Raw ensemble score sum_m alpha_m * h_m(X)."""
        X = np.asarray(X, dtype=np.float64)
        scores = np.zeros(len(X), dtype=np.float64)
        for (feat, thresh, pol), alpha in zip(self.stumps_, self.alphas_):
            scores += alpha * stump_predict(X, feat, thresh, pol)
        return scores

    def predict(self, X):
        """Return predicted class labels in {-1, +1}."""
        return np.where(self.decision_function(X) >= 0.0, 1, -1).astype(np.int64)

    def margins(self, X, y_pm1):
        """Normalized classification margins y * sum(alpha_m h_m(x)) / sum(alpha_m) in [-1, +1]."""
        y = np.where(np.asarray(y_pm1) > 0, 1.0, -1.0)
        alpha_sum = float(np.sum(self.alphas_))
        if alpha_sum <= 0.0:
            return np.zeros(len(y), dtype=np.float64)
        return (y * self.decision_function(X)) / alpha_sum
