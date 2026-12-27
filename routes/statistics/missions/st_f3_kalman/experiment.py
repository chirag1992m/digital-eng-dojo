import numpy as np


def simulate_target(T=100, obs_noise=3.0, seed=7):
    rng = np.random.default_rng(seed)
    dt = 1.0
    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    q_acc = 0.015
    Q = q_acc * np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64) + 1e-4 * np.eye(2)
    R = np.array([[float(obs_noise) ** 2]], dtype=np.float64)

    true_x = np.zeros((T, 2), dtype=np.float64)
    true_x[0] = [0.0, 1.2]
    for t in range(1, T):
        w = rng.multivariate_normal(np.zeros(2), Q)
        true_x[t] = F @ true_x[t - 1] + w

    zs = true_x[:, :1] + rng.normal(0.0, float(obs_noise), size=(T, 1))
    blackout = slice(40, 60)
    zs[blackout] = np.nan
    return true_x, zs, F, H, Q, R, blackout


def run(m, lab, obs_noise=3.0):
    obs_noise = float(obs_noise)
    lab.status("Simulating 1D moving target with a 20-step GPS blackout", 0.2)
    true_x, zs, F, H, Q, R, blackout = simulate_target(T=100, obs_noise=obs_noise, seed=7)
    T = len(zs)
    x0 = np.array([0.0, 0.0], dtype=np.float64)
    P0 = np.diag([25.0, 4.0])

    lab.status("Running forward Kalman filter and backward RTS smoother", 0.6)
    xf, Pf, xs, Ps = m.kalman_filter_and_smooth(zs, F, H, Q, R, x0, P0)

    obs_mask = ~np.isnan(zs[:, 0])
    gap_mask = ~obs_mask

    raw_obs_rmse = float(np.sqrt(np.mean((zs[obs_mask, 0] - true_x[obs_mask, 0]) ** 2)))
    kf_obs_rmse = float(np.sqrt(np.mean((xf[obs_mask, 0] - true_x[obs_mask, 0]) ** 2)))
    rts_obs_rmse = float(np.sqrt(np.mean((xs[obs_mask, 0] - true_x[obs_mask, 0]) ** 2)))

    kf_all_rmse = float(np.sqrt(np.mean((xf[:, 0] - true_x[:, 0]) ** 2)))
    rts_all_rmse = float(np.sqrt(np.mean((xs[:, 0] - true_x[:, 0]) ** 2)))

    kf_gap_rmse = float(np.sqrt(np.mean((xf[gap_mask, 0] - true_x[gap_mask, 0]) ** 2)))
    rts_gap_rmse = float(np.sqrt(np.mean((xs[gap_mask, 0] - true_x[gap_mask, 0]) ** 2)))

    kf_vel_rmse = float(np.sqrt(np.mean((xf[:, 1] - true_x[:, 1]) ** 2)))
    rts_vel_rmse = float(np.sqrt(np.mean((xs[:, 1] - true_x[:, 1]) ** 2)))

    lab.chart("track", f"Position tracking with GPS blackout at t = 40..59 (σ = {obs_noise} m)",
              "time step t", "position (m)")
    for t in range(T):
        lab.point("track", "True position", t, float(true_x[t, 0]))
        lab.point("track", "Kalman filter (causal)", t, float(xf[t, 0]))
        lab.point("track", "RTS smoother (acausal)", t, float(xs[t, 0]))
        if obs_mask[t]:
            lab.point("track", "Raw GPS", t, float(zs[t, 0]))

    lab.chart("std", "Position uncertainty √P[0,0]: grows in blackout, snaps back at t = 60",
              "time step t", "posterior std (m)")
    for t in range(T):
        lab.point("std", "Kalman filter std", t, float(np.sqrt(max(Pf[t, 0, 0], 0.0))))
        lab.point("std", "RTS smoother std", t, float(np.sqrt(max(Ps[t, 0, 0], 0.0))))

    lab.chart("rmse", "Position RMSE comparison", "segment", "RMSE (m)", kind="bar")
    lab.bar("rmse", "Observed steps", raw_obs_rmse, "Raw GPS")
    lab.bar("rmse", "Observed steps", kf_obs_rmse, "Kalman filter")
    lab.bar("rmse", "Observed steps", rts_obs_rmse, "RTS smoother")
    lab.bar("rmse", "Blackout (t=40..59)", kf_gap_rmse, "Kalman filter")
    lab.bar("rmse", "Blackout (t=40..59)", rts_gap_rmse, "RTS smoother")
    lab.bar("rmse", "All steps", kf_all_rmse, "Kalman filter")
    lab.bar("rmse", "All steps", rts_all_rmse, "RTS smoother")

    lab.metric("Raw GPS RMSE (observed)", raw_obs_rmse, "m", f"nominal σ = {obs_noise:.1f} m")
    lab.metric("Kalman RMSE (observed)", kf_obs_rmse, "m", f"{100 * (1 - kf_obs_rmse / raw_obs_rmse):.0f}% reduction vs raw")
    lab.metric("Kalman RMSE (blackout)", kf_gap_rmse, "m", f"all steps = {kf_all_rmse:.2f} m")
    lab.metric("RTS RMSE (blackout)", rts_gap_rmse, "m", f"all steps = {rts_all_rmse:.2f} m")
    lab.metric("Hidden velocity RMSE", rts_vel_rmse, "m/step", f"Kalman = {kf_vel_rmse:.2f} (never observed!)")

    lab.answer("kf_obs_rmse", kf_obs_rmse)
    lab.answer("rts_gap_rmse", rts_gap_rmse)
    lab.goal(
        kf_obs_rmse < 0.72 * raw_obs_rmse and rts_all_rmse < kf_all_rmse and rts_gap_rmse < kf_gap_rmse,
        f"Kalman observed RMSE = {kf_obs_rmse:.2f} m vs GPS {raw_obs_rmse:.2f} m; RTS blackout RMSE = {rts_gap_rmse:.2f} m vs Kalman {kf_gap_rmse:.2f} m.",
    )
