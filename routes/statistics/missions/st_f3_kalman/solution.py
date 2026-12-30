"""Linear-Gaussian state-space tracking: Kalman filter (Joseph form) and RTS smoother."""
import numpy as np


def kalman_predict(x, P, F, Q):
    """One-step linear-Gaussian prediction: x_pred = F @ x, P_pred = F @ P @ F.T + Q.

    Returns (x_pred, P_pred) with shapes (d,) and (d, d).
    """
    x = np.asarray(x, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def kalman_update(x_pred, P_pred, z, H, R):
    """Measurement update with Joseph-form covariance update.

    If z is None or contains NaN, skip the update and return (x_pred.copy(), P_pred.copy()).
    Otherwise return (x_upd, P_upd) with P_upd = (I - K H) P_pred (I - K H)^T + K R K^T.
    """
    x_pred = np.asarray(x_pred, dtype=np.float64)
    P_pred = np.asarray(P_pred, dtype=np.float64)
    if z is None:
        return x_pred.copy(), P_pred.copy()
    z_arr = np.asarray(z, dtype=np.float64)
    if np.any(np.isnan(z_arr)):
        return x_pred.copy(), P_pred.copy()
    H = np.asarray(H, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    y = z_arr - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = np.linalg.solve(S, H @ P_pred).T
    x_upd = x_pred + K @ y
    I_KH = np.eye(len(x_pred), dtype=np.float64) - K @ H
    P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T
    P_upd = 0.5 * (P_upd + P_upd.T)
    return x_upd, P_upd


def kalman_filter_and_smooth(zs, F, H, Q, R, x0, P0):
    """Run forward Kalman filter and backward Rauch-Tung-Striebel (RTS) smoother.

    Convention: (x0, P0) is the prior at t = 0 before observing zs[0].
    At t = 0: x_pred[0], P_pred[0] = x0, P0; update with zs[0].
    At t >= 1: predict from (x_filt[t-1], P_filt[t-1]), then update with zs[t].
    Returns (x_filt, P_filt, x_smooth, P_smooth) of shapes (T, d), (T, d, d), (T, d), (T, d, d).
    """
    F = np.asarray(F, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    x0 = np.asarray(x0, dtype=np.float64)
    P0 = np.asarray(P0, dtype=np.float64)

    T = len(zs)
    d = len(x0)
    x_pred = np.zeros((T, d), dtype=np.float64)
    P_pred = np.zeros((T, d, d), dtype=np.float64)
    x_filt = np.zeros((T, d), dtype=np.float64)
    P_filt = np.zeros((T, d, d), dtype=np.float64)

    for t in range(T):
        if t == 0:
            xp, Pp = x0.copy(), P0.copy()
        else:
            xp, Pp = kalman_predict(x_filt[t - 1], P_filt[t - 1], F, Q)
        x_pred[t], P_pred[t] = xp, Pp
        x_filt[t], P_filt[t] = kalman_update(xp, Pp, zs[t], H, R)

    x_smooth = np.copy(x_filt)
    P_smooth = np.copy(P_filt)
    for t in range(T - 2, -1, -1):
        G = np.linalg.solve(P_pred[t + 1], F @ P_filt[t]).T
        x_smooth[t] = x_filt[t] + G @ (x_smooth[t + 1] - x_pred[t + 1])
        P_smooth[t] = P_filt[t] + G @ (P_smooth[t + 1] - P_pred[t + 1]) @ G.T
        P_smooth[t] = 0.5 * (P_smooth[t] + P_smooth[t].T)

    return x_filt, P_filt, x_smooth, P_smooth
