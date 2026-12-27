META = dict(
    act=6, n=3, year=1960, title="Track hidden state with the Kalman filter",
    tag="Kalman filter & RTS smoother",
    minutes=20, concepts=["kalman"],
    models="Apollo guidance, GPS/IMU sensor fusion, robotics SLAM, and macroeconomic state-space models",
    brief="""
A noisy GPS sensor tells you roughly where a moving vehicle is, never how fast it is moving—and occasionally drops out altogether inside a tunnel. If the hidden state `x_t = [position, velocity]ᵀ` evolves linearly with Gaussian process noise `Q`, and observations `z_t = H x_t + v_t` have Gaussian sensor noise `R`, the **Kalman filter** computes the exact Bayes-optimal posterior distribution `N(x_{t|t}, P_{t|t})` online in two closed-form steps:

1. **Predict:** `x_pred = F x`, `P_pred = F P Fᵀ + Q`.
2. **Update:** compute innovation `y = z − H x_pred`, innovation covariance `S = H P_pred Hᵀ + R`, and Kalman gain `K = P_pred Hᵀ S⁻¹`. Update the covariance using the **Joseph stabilized form** `(I − K H) P_pred (I − K H)ᵀ + K R Kᵀ`, which preserves symmetry and positive semi-definiteness even under floating-point roundoff.

Once all measurements `z_{0:T−1}` have arrived, a single backward pass—the **Rauch–Tung–Striebel (RTS) smoother**—propagates future information back through time, turning a dead-reckoning drift during a GPS blackout into a crisp bridged trajectory.

Implement `kalman_predict`, `kalman_update`, and `kalman_filter_and_smooth` in pure NumPy.
""",
    refs=[],
    reads=[
        dict(t="Kalman (1960) — A New Approach to Linear Filtering and Prediction Problems", u="https://www.cs.unc.edu/~welch/kalman/media/pdf/Kalman1960.pdf"),
        dict(t="Bzarg — How a Kalman filter works, in pictures", u="https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/"),
        dict(t="Welch & Bishop — An Introduction to the Kalman Filter", u="https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf"),
    ],
    hints=[
        "In `kalman_update`, if `z is None` or `np.any(np.isnan(z))`, skip the measurement update and return `(x_pred.copy(), P_pred.copy())` so the filter coasts cleanly through sensor blackouts.",
        "For the Joseph-form covariance update, write `I_KH = np.eye(len(x_pred)) - K @ H` and `P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T` — it is mathematically equal to `(I - K H) P_pred` but guaranteed symmetric PSD.",
        "In the backward RTS pass (`t = T - 2` down to `0`), compute the smoother gain `G = np.linalg.solve(P_pred[t + 1], F @ P_filt[t]).T`, then `x_smooth[t] = x_filt[t] + G @ (x_smooth[t + 1] - x_pred[t + 1])` and `P_smooth[t] = P_filt[t] + G @ (P_smooth[t + 1] - P_pred[t + 1]) @ G.T`.",
    ],
    predict=[
        dict(id="kf_obs_rmse", q="GPS noise is `σ = 3.0` meters. On observed timestamps (outside the blackout), what is the position RMSE of the **causal Kalman filter**?", lo=0.3, hi=4.0, step=0.05, start=2.0, tol=0.6, unit="m"),
        dict(id="rts_gap_rmse", q="During the **20-step GPS blackout** (`t = 40..59`), the forward filter drifts with no new GPS readings. What is the position RMSE of the **backward RTS smoother** over those 20 blackout steps?", lo=0.3, hi=8.0, step=0.1, start=3.5, tol=1.2, unit="m"),
    ],
    knobs=[dict(id="obs_noise", label="GPS observation noise σ (m)", options=[1.0, 3.0, 8.0], default=3.0)],
    goal="Causal Kalman filter cuts observed position RMSE by > 28% vs raw GPS, and the backward RTS smoother beats the forward filter overall and across the blackout.",
    debrief="""
**1. Sensor fusion beats raw measurements dramatically.** Even though GPS only observes position—never velocity—the Kalman filter learns velocity from the dynamics matrix `F` and averages out measurement noise optimally across time.

**2. Uncertainty swells during blackout and snaps back on re-acquisition.** Between `t = 40` and `t = 59`, no updates occur: `kalman_predict` keeps adding `Q` every step, so position standard deviation `√P_{0,0}` climbs monotonically. The instant GPS returns at `t = 60`, the large `P_pred` produces a large Kalman gain `K`, snapping the estimate and uncertainty straight back onto the truth.

**3. Smoothing sees around corners.** The causal filter cannot know the vehicle accelerated during the tunnel until `t = 60`. The RTS backward pass propagates the `t = 60` fix backward through `G_t = P_{t|t} Fᵀ P_{t+1|t}⁻¹`, slashing blackout error and turning the sawtooth uncertainty ramp into a low symmetric arch.

**On real data.** On 100 years of real Nile flow, we hid 1921 to 1940 from the filter. It carries on with a flat forecast, and the smoother's uncertainty doubles from about **48** to **99** in the middle of the gap. All **20** hidden measurements fall inside the 95% band. That band includes the measurement noise, not only the uncertainty about the underlying level.
""",
)
