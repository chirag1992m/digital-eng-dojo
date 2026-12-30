"""Linear-Gaussian state-space tracking: Kalman filter (Joseph form) and RTS smoother."""
import numpy as np


def kalman_predict(x, P, F, Q):
    """One-step linear-Gaussian prediction: x_pred = F @ x, P_pred = F @ P @ F.T + Q.

    Returns (x_pred, P_pred) with shapes (d,) and (d, d).
    """
    # TODO 1: compute predicted state mean and covariance.
    raise NotImplementedError


def kalman_update(x_pred, P_pred, z, H, R):
    """Measurement update with Joseph-form covariance update.

    If z is None or contains NaN, skip the update and return (x_pred.copy(), P_pred.copy()).
    Otherwise return (x_upd, P_upd) with P_upd = (I - K H) P_pred (I - K H)^T + K R K^T.
    """
    # TODO 2: handle missing z, compute innovation y, innovation cov S, gain K, x_upd, and Joseph P_upd.
    raise NotImplementedError


def kalman_filter_and_smooth(zs, F, H, Q, R, x0, P0):
    """Run forward Kalman filter and backward Rauch-Tung-Striebel (RTS) smoother.

    Convention: (x0, P0) is the prior at t = 0 before observing zs[0].
    At t = 0: x_pred[0], P_pred[0] = x0, P0; update with zs[0].
    At t >= 1: predict from (x_filt[t-1], P_filt[t-1]), then update with zs[t].
    Returns (x_filt, P_filt, x_smooth, P_smooth) of shapes (T, d), (T, d, d), (T, d), (T, d, d).
    """
    # TODO 3: run the forward Kalman pass storing x_pred, P_pred, x_filt, P_filt, then backward RTS pass.
    raise NotImplementedError
