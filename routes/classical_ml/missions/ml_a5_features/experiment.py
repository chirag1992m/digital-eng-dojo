import numpy as np
from cml_lab.real import load_bike
from cml_lab.utils import r2_score, rmse, sigmoid


def _runge(x):
    return 1.0 / (1.0 + 25.0 * np.asarray(x) ** 2)


def _fit_lin(Z, y):
    A = np.column_stack([np.ones(len(Z)), Z])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def _pred_lin(Z, w):
    return np.column_stack([np.ones(len(Z)), Z]) @ w


def _fit_logreg(Z, y, l2=1e-3, iters=12):
    A = np.column_stack([Z, np.ones(len(Z))])
    th = np.zeros(A.shape[1])
    reg = l2 * np.eye(A.shape[1])
    for _ in range(iters):
        p = sigmoid(A @ th)
        H = (A.T * (p * (1.0 - p))) @ A / len(y) + reg
        th -= np.linalg.solve(H, A.T @ (p - y) / len(y) + reg @ th)
    return th


def _acc_logreg(Z, y, th):
    return 100.0 * float(np.mean((np.column_stack([Z, np.ones(len(Z))]) @ th >= 0.0) == (y == 1)))


def _xor(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    y = (X[:, 0] * X[:, 1] > 0.0).astype(np.int64)
    return X, y


def run(m, lab, degree=13):
    degree = int(degree)
    x_tr = np.linspace(-1.0, 1.0, 14)
    y_tr = _runge(x_tr)
    x_te = np.linspace(-1.0, 1.0, 201)
    y_te = _runge(x_te)
    knots = np.array([-0.4, -0.15, 0.0, 0.15, 0.4])

    lab.status("Fitting a global polynomial and a cubic spline to Runge's function", 0.2)
    p_poly = _pred_lin(m.poly_features(x_te, degree), _fit_lin(m.poly_features(x_tr, degree), y_tr))
    p_spl = _pred_lin(m.cubic_spline_basis(x_te, knots), _fit_lin(m.cubic_spline_basis(x_tr, knots), y_tr))
    centers = np.linspace(-1.0, 1.0, 9)
    p_rbf = _pred_lin(m.rbf_features(x_te, centers, 12.0), _fit_lin(m.rbf_features(x_tr, centers, 12.0), y_tr))

    lab.chart("runge", f"Runge's phenomenon: degree-{degree} polynomial vs cubic spline (14 equispaced points)", "x", "f(x)")
    for i in range(0, 201, 2):
        lab.point("runge", "true 1 / (1 + 25x²)", x_te[i], y_te[i])
        lab.point("runge", f"polynomial (degree {degree})", x_te[i], p_poly[i])
        lab.point("runge", "cubic spline (5 knots)", x_te[i], p_spl[i])

    lab.status("Sweeping polynomial degree", 0.45)
    lab.chart("deg_err", "Worst-case error on [-1, 1] vs number of basis functions", "basis functions", "max |error|", logy=True)
    err_by_deg = {}
    for d in range(1, 14):
        pd = _pred_lin(m.poly_features(x_te, d), _fit_lin(m.poly_features(x_tr, d), y_tr))
        err_by_deg[d] = float(np.max(np.abs(pd - y_te)))
        lab.point("deg_err", "global polynomial", d, err_by_deg[d])
    for K in range(1, 9):
        ks = np.linspace(-0.6, 0.6, K + 2)[1:-1]
        ps = _pred_lin(m.cubic_spline_basis(x_te, ks), _fit_lin(m.cubic_spline_basis(x_tr, ks), y_tr))
        lab.point("deg_err", "cubic spline", 3 + K, float(np.max(np.abs(ps - y_te))))
    err_poly = float(np.max(np.abs(p_poly - y_te)))
    err_spl = float(np.max(np.abs(p_spl - y_te)))

    lab.status("Crossing binned features on XOR quadrants", 0.7)
    X_tr, c_tr = _xor(1200, 3)
    X_te, c_te = _xor(1200, 4)
    raw_acc = _acc_logreg(X_te, c_te, _fit_logreg(X_tr, c_tr))
    lab.chart("xor_bins", "XOR quadrants: linear logistic on binned feature crosses", "bins per feature", "test accuracy (%)",
              ref={"y": raw_acc, "label": f"raw x0, x1 ({raw_acc:.0f}%)"})
    acc_by_bins = {}
    for B in range(2, 13):
        Z_tr, edges = m.binned_feature_cross(X_tr, n_bins=B)
        Z_te, _ = m.binned_feature_cross(X_te, n_bins=B, edges=edges)
        acc_by_bins[B] = _acc_logreg(Z_te, c_te, _fit_logreg(Z_tr, c_tr))
        lab.point("xor_bins", "binned feature cross", B, acc_by_bins[B])

    lab.status("Predicting real hourly bike rentals", 0.85)
    B = load_bike()
    odd = np.arange(len(B["cnt"])) // 168 % 2 == 1  # hold out every second week
    hr, wd, y = B["hr"], B["workingday"], np.sqrt(B["cnt"])
    day = wd == 1
    lab.chart("real_hours", "Real data: DC bike rentals through a working day, fitted by hour alone", "hour of day", "√rentals per hour")
    h_all = np.arange(24.0)
    u = lambda h: (h - 11.5) / 11.5
    hk = u(np.array([3.0, 5.0, 6.5, 7.5, 8.5, 9.5, 12.0, 15.0, 16.5, 18.0, 20.0]))
    w_p = _fit_lin(m.poly_features(u(hr[day & ~odd]), 5), y[day & ~odd])
    w_s = _fit_lin(m.cubic_spline_basis(u(hr[day & ~odd]), hk), y[day & ~odd])
    c_p, c_s = _pred_lin(m.poly_features(u(h_all), 5), w_p), _pred_lin(m.cubic_spline_basis(u(h_all), hk), w_s)
    for h in range(24):
        lab.point("real_hours", "observed mean", h, float(np.mean(y[day & (hr == h)])))
        lab.point("real_hours", "degree-5 polynomial", h, c_p[h])
        lab.point("real_hours", "cubic spline (11 knots)", h, c_s[h])
    one_hot = lambda q: (hr[q][:, None] == np.arange(24)).astype(np.float64)
    edges = (np.arange(23) + 0.5, np.r_[0.5, np.full(22, 9.0)])
    fits = {
        "hour as one number": lambda q: np.column_stack([hr[q], wd[q]]),
        "hour one-hot + working day": lambda q: np.column_stack([one_hot(q), wd[q]]),
        "hour × working day cross": lambda q: m.binned_feature_cross(np.column_stack([hr[q], wd[q]]), n_bins=24, edges=edges)[0],
    }
    lab.chart("real_cross", "Real data: held-out R² of a linear model on hour and working day only", "features", "R² (%)", kind="bar")
    real = {}
    for name, enc in fits.items():
        real[name] = 100.0 * r2_score(y[odd], _pred_lin(enc(odd), _fit_lin(enc(~odd), y[~odd])))
        lab.bar("real_cross", name, real[name], "held-out weeks")
    lab.metric("Bike rentals: R² with the cross", real["hour × working day cross"], "%", f"one-hot without cross {real['hour one-hot + working day']:.1f}%, raw hour {real['hour as one number']:.1f}%")

    lab.metric(f"Polynomial (deg {degree}) max error", err_poly, "", f"RMSE = {rmse(y_te, p_poly):.3f}")
    lab.metric("Cubic spline max error", err_spl, "", f"8 basis functions, RMSE = {rmse(y_te, p_spl):.3f}")
    lab.metric("RBF basis max error", float(np.max(np.abs(p_rbf - y_te))), "", "9 Gaussian bumps")
    lab.metric("XOR accuracy with 8×8 cross", acc_by_bins[8], "%", f"raw features = {raw_acc:.1f}%, 5×5 cross = {acc_by_bins[5]:.1f}%")

    lab.answer("poly_err", err_by_deg[13])
    lab.answer("cross_r2", real["hour × working day cross"])

    ok = err_by_deg[13] > 5.0 * err_spl and raw_acc < 60.0 and real["hour × working day cross"] > real["hour one-hot + working day"] + 3.0
    lab.goal(ok, f"Degree 13 max error {err_by_deg[13]:.2f} vs spline {err_spl:.3f}; real bike R² {real['hour one-hot + working day']:.1f}% -> {real['hour × working day cross']:.1f}% with the cross.")
