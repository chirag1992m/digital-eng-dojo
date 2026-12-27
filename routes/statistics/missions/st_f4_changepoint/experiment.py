import numpy as np
from stat_lab.real import load_nile


def run(m, lab, shift_sigma=1.5):
    shift = float(shift_sigma)
    lab.status(f"Generating 3-regime stream (shift = ±{shift}σ at t = 120, 240)", 0.15)
    rng = np.random.default_rng(19)
    T1, T2, T3 = 120, 120, 80
    T = T1 + T2 + T3
    x = np.concatenate([
        rng.normal(0.0, 1.0, size=T1),
        rng.normal(shift, 1.0, size=T2),
        rng.normal(-shift, 1.0, size=T3),
    ])

    k_opt = 0.5 * shift
    h_ref = 4.5
    alarms, sp, sn = m.cusum_detect(x, mu0=0.0, k=k_opt, h=h_ref)

    lab.status("Running exact Bayesian Online Changepoint Detection (BOCPD)", 0.45)
    R_mat, expected_rl, cp_prob = m.bocpd(
        x, hazard=1.0 / 100.0, mu0=0.0, kappa0=0.25, alpha0=2.0, beta0=1.5
    )
    map_rl = np.argmax(R_mat, axis=1)

    lab.status("Sweeping CUSUM threshold h over 80 Monte Carlo streams", 0.75)
    mc_rng = np.random.default_rng(101)
    n_trials = 80
    streams = np.hstack([
        mc_rng.normal(0.0, 1.0, size=(n_trials, 120)),
        mc_rng.normal(shift, 1.0, size=(n_trials, 80)),
    ])
    hs = [2.0, 3.0, 4.0, 4.5, 5.5, 7.0, 9.0]
    frontier = []
    ref_delay, ref_far = None, None
    for h_val in hs:
        fa = 0
        delays = []
        for s in range(n_trials):
            al, _, _ = m.cusum_detect(streams[s], mu0=0.0, k=k_opt, h=h_val)
            pre = [t for t in al if t < 120]
            post = [t for t in al if t >= 120]
            if pre:
                fa += 1
            delays.append((post[0] - 120) if post else 80)
        far_pct = 100.0 * fa / n_trials
        mean_delay = float(np.mean(delays))
        frontier.append((h_val, far_pct, mean_delay))
        if abs(h_val - h_ref) < 1e-9:
            ref_delay, ref_far = mean_delay, far_pct

    lab.chart("bocpd", f"BOCPD run length on stream with shifts at t = 120 (+{shift}σ) and t = 240 (−{shift}σ)",
              "time step t", "run length (steps)")
    for t in range(0, T, 2):
        lab.point("bocpd", "Expected run length E[r_t]", t, float(expected_rl[t]))
        lab.point("bocpd", "MAP run length", t, float(map_rl[t]))

    lab.chart("cusum", f"Two-sided CUSUM statistics (k = {k_opt:.2f}, h = {h_ref})",
              "time step t", "CUSUM statistic", ref={"y": h_ref, "label": "threshold h"})
    for t in range(0, T, 2):
        lab.point("cusum", "S_pos (upward)", t, float(min(sp[t], 40.0)))
        lab.point("cusum", "S_neg (downward)", t, float(min(sn[t], 40.0)))

    lab.chart("frontier", f"CUSUM tradeoff frontier across thresholds h = 2..9 (shift = {shift}σ)",
              "false alarm rate before t=120 (%)", "mean detection delay (steps)", kind="scatter")
    for h_val, far_pct, mean_delay in frontier:
        lab.point("frontier", f"h = {h_val}", far_pct, mean_delay)

    first_post = [t for t in alarms if t >= 120]
    stream_delay = (first_post[0] - 120) if first_post else 120
    pre_false = sum(1 for t in alarms if t < 120)

    lab.metric("CUSUM mean delay (h=4.5)", ref_delay, "steps", f"80 trials, false alarm rate = {ref_far:.1f}%")
    lab.metric("CUSUM delay on demo stream", stream_delay, "steps", f"{pre_false} pre-shift alarms")
    lab.metric("BOCPD E[r_t] before shift", float(expected_rl[119]), "steps", "at t = 119")
    lab.metric("BOCPD E[r_t] at t = 135", float(expected_rl[135]), "steps", f"MAP = {int(map_rl[135])} (15 steps after shift)")
    lab.metric("BOCPD E[r_t] at t = 255", float(expected_rl[255]), "steps", f"MAP = {int(map_rl[255])} (15 steps after 2nd shift)")

    _real_data(m, lab)
    lab.answer("cusum_delay", ref_delay)
    lab.answer("bocpd_rl_135", float(expected_rl[135]))
    lab.goal(
        ref_delay < 20.0 and ref_far < 15.0 and expected_rl[135] < 35.0,
        f"CUSUM mean delay = {ref_delay:.1f} steps ({ref_far:.1f}% FAR); BOCPD E[r_135] collapsed from {expected_rl[119]:.1f} to {expected_rl[135]:.1f}.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    year, flow = load_nile()
    base = flow[:20]
    z = (flow - base.mean()) / base.std(ddof=1)
    alarms, _, S = m.cusum_detect(z, 0.0, 0.5, 4.0)
    _, run_len, _ = m.bocpd(z, 0.01, 0.0, 1.0, 2.0, 2.0)
    lab.chart("real_nile", "Real data: annual flow of the Nile, monitored year by year (first 20 years as baseline)", "year", "detector value")
    for t, y in enumerate(year):
        lab.point("real_nile", "CUSUM for a drop (alarm above 4)", int(y), float(S[t]))
        lab.point("real_nile", "BOCPD expected years since change", int(y), float(run_len[t]))
    start = year - np.round(run_len)
    lab.metric("Nile: first CUSUM alarm", int(year[alarms[0]]) if len(alarms) else 0, "", f"by 1910 BOCPD dates the change to {int(start[year == 1910][0])}; mean flow {flow[year < 1899].mean():.0f} up to 1898, {flow[year >= 1899].mean():.0f} after")
