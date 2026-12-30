import numpy as np
from stat_lab.real import load_quakes, load_berkeley


def _simulate_ab_batch(rng, n_total, drop_rate, n_trials):
    """Simulate A/A tests (zero true lift) where a fraction `drop_rate` of treatment traffic
    is lost exclusively from non-converting bounced sessions (30% of all traffic)."""
    # Population: 70% engaged users (convert at 30/70 = 42.857%), 30% bounced/bot users (0% convert).
    # Overall true conversion rate = 30.0% in BOTH arms.
    p_conv = 0.30
    p_nonconv_obs_trt = max(0.0, 0.70 - drop_rate)
    p_drop = min(0.29, drop_rate)

    n_ctrl_arr = rng.binomial(n_total, 0.5, size=n_trials)
    n_trt_raw = n_total - n_ctrl_arr

    conv_c = rng.binomial(n_ctrl_arr, p_conv)
    nonconv_c = n_ctrl_arr - conv_c

    # Treatment: multinomial into (convert, observed non-convert, silently dropped non-convert)
    probs = np.array([p_conv, p_nonconv_obs_trt, p_drop], dtype=np.float64)
    probs /= probs.sum()
    draws = rng.multinomial(n_trt_raw, probs)
    conv_t = draws[:, 0]
    nonconv_t = draws[:, 1]
    n_trt_obs = conv_t + nonconv_t
    return n_ctrl_arr, n_trt_obs, conv_c, nonconv_c, conv_t, nonconv_t


def run(m, lab, drop_rate=0.02):
    lab.chart("srm_n", f"SRM detection power vs traffic size (drop = {100 * drop_rate:.1f}%, α = 0.001)",
              "total users (N)", "detection rate (%)", logx=True, ref={"y": 80.0, "label": "80% power"})
    lab.chart("fake", "How asymmetric telemetry loss creates fake conversion wins (N = 200k, true lift = 0)",
              "treatment drop rate (%)", "false positive / alarm rate (%)", ref={"y": 5.0, "label": "5% nominal α"})

    sizes = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]
    rng = np.random.default_rng(2024)
    n_trials = 300
    srm_200k = 0.0
    fake_200k = 0.0
    mean_lift_200k = 0.0
    chi2_vs_g_gap = 0.0

    lab.status("Sweeping traffic size N = 1k .. 200k", 0.25)
    for n in sizes:
        nc, nt, cc, ncc, ct, nct = _simulate_ab_batch(rng, n, drop_rate, n_trials)
        srm_hits = 0
        g_hits = 0
        fake_hits = 0
        lifts = []
        gaps = []
        for i in range(n_trials):
            is_srm, _, c_stat = m.check_srm([nc[i], nt[i]], [0.5, 0.5], alpha=0.001)
            exp = 0.5 * (nc[i] + nt[i])
            g_stat, _, g_p = m.g_test_gof([nc[i], nt[i]], [exp, exp])
            srm_hits += int(is_srm)
            g_hits += int(g_p < 0.001)
            gaps.append(abs(c_stat - g_stat))

            _, _, conv_p = m.chi2_independence([[cc[i], ncc[i]], [ct[i], nct[i]]])
            r_c = cc[i] / nc[i]
            r_t = ct[i] / nt[i]
            lifts.append(100.0 * (r_t - r_c) / r_c)
            fake_hits += int(conv_p < 0.05)

        srm_pct = 100.0 * srm_hits / n_trials
        g_pct = 100.0 * g_hits / n_trials
        fake_pct = 100.0 * fake_hits / n_trials
        lab.point("srm_n", "SRM alarm (χ² test)", n, srm_pct)
        lab.point("srm_n", "SRM alarm (G-test)", n, g_pct)
        lab.point("srm_n", "Fake conversion win (p < 0.05)", n, fake_pct)
        if n == 200_000:
            srm_200k = srm_pct
            fake_200k = fake_pct
            mean_lift_200k = float(np.mean(lifts))
            chi2_vs_g_gap = float(np.mean(gaps))

    lab.status("Sweeping asymmetric drop rate 0% .. 4% at N = 200k", 0.70)
    rng_d = np.random.default_rng(77)
    drops = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
    for d in drops:
        nc, nt, cc, ncc, ct, nct = _simulate_ab_batch(rng_d, 200_000, d, 200)
        srm_h = fake_h = 0
        for i in range(200):
            is_srm, _, _ = m.check_srm([nc[i], nt[i]], [0.5, 0.5], alpha=0.001)
            _, _, conv_p = m.chi2_independence([[cc[i], ncc[i]], [ct[i], nct[i]]])
            srm_h += int(is_srm)
            fake_h += int(conv_p < 0.05)
        lab.point("fake", "SRM alarm (α = 0.001)", 100.0 * d, 100.0 * srm_h / 200)
        lab.point("fake", "Fake conversion win (α = 0.05)", 100.0 * d, 100.0 * fake_h / 200)

    lab.metric("SRM power at N = 200k", srm_200k, "%", f"at {100 * drop_rate:.1f}% drop, α = 0.001")
    lab.metric("Fake conversion wins", fake_200k, "%", f"mean illusory lift {mean_lift_200k:+.2f}% rel")
    lab.metric("Mean |χ² − G|", chi2_vs_g_gap, "", "Pearson vs Wilks agreement at N = 200k")

    _real_data(m, lab)
    lab.answer("srm_power", srm_200k)
    lab.answer("fake_win", fake_200k)
    if drop_rate == 0.0:
        ok = srm_200k < 2.0 and fake_200k < 9.0
        msg = f"With no drop, SRM false alarm rate is {srm_200k:.1f}% and conversion false positives are {fake_200k:.1f}%."
    else:
        ok = srm_200k > 75.0 and fake_200k > 65.0
        msg = f"At {100 * drop_rate:.1f}% drop and N=200k, SRM catches {srm_200k:.1f}% of runs while unguarded tests falsely ship {fake_200k:.1f}%."
    lab.goal(ok, msg)


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    day, mag = load_quakes()
    names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    share = np.array([53, 52, 52, 52, 52, 52, 52]) / 365.0
    lab.chart("real_weekday", "Real data: do earthquakes prefer a weekday? (magnitude 5+, 2023)", "weekday", "earthquakes", kind="bar")
    obs = np.bincount(np.floor(day).astype(np.int64) % 7, minlength=7).astype(np.float64)
    for d in range(7):
        lab.bar("real_weekday", names[d], obs[d], "observed")
        lab.bar("real_weekday", names[d], float(obs.sum() * share[d]), "expected if uniform")
    chi, _, p_all = m.chi2_gof(obs, obs.sum() * share)
    first = np.floor(day)[np.r_[True, np.diff(day) > 0.5]].astype(np.int64)
    quiet = np.bincount(first % 7, minlength=7).astype(np.float64)
    p_quiet = m.chi2_gof(quiet, quiet.sum() * share)[2]
    lab.metric("Weekday test, all earthquakes: p", p_all, "", f"χ² = {chi:.0f}; p = {p_quiet:.2f} using only the {int(quiet.sum())} that follow 12 quiet hours")
    dept, female, admitted = load_berkeley()
    table = lambda k: np.array([[np.sum(k & (female == f) & (admitted == a)) for a in (1, 0)] for f in (0, 1)], dtype=np.float64)
    p_dept = [m.chi2_independence(table(dept == d))[2] for d in range(6)]
    lab.metric("Berkeley 1973, admission vs sex: χ²", m.chi2_independence(table(dept >= 0))[0], "", f"pooled over departments; within departments, p < 0.05 in only {sum(p < 0.05 for p in p_dept)} of 6")
