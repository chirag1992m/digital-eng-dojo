import numpy as np
from stat_lab.real import load_heart
from stat_lab.datasets import make_survival_cohort


def _km_median(event_times, surv, max_time):
    idx = np.where(surv <= 0.5)[0]
    if len(idx) > 0:
        return float(event_times[idx[0]])
    return float(max_time)


def _km_rmst(event_times, surv, tau):
    """Restricted mean survival time (area under step-function KM curve up to tau)."""
    t_prev, s_prev, area = 0.0, 1.0, 0.0
    for tk, sk in zip(event_times, surv):
        if tk >= tau:
            area += s_prev * (tau - t_prev)
            return float(area)
        area += s_prev * (tk - t_prev)
        t_prev, s_prev = float(tk), float(sk)
    area += s_prev * max(0.0, tau - t_prev)
    return float(area)


def run(m, lab, hazard_ratio=0.55):
    base_rate = 0.08
    true_med_ctrl = float(np.log(2.0) / base_rate)
    true_med_treat = float(np.log(2.0) / (base_rate * hazard_ratio))

    lab.chart("km", f"Kaplan-Meier survival curves (true HR = {hazard_ratio})",
              "time", "survival probability S(t)", ref={"y": 0.5, "label": "Median S(t)=0.5"})
    lab.chart("med_cmp", "Treatment-arm median survival: True vs Kaplan-Meier vs Naive uncensored",
              "method", "estimated median time", kind="bar", ref={"y": true_med_treat, "label": "True median"})
    lab.chart("censor_sweep", "Bias vs censoring severity: Kaplan-Meier vs dropping censored users",
              "censoring fraction (%)", "estimated treatment median", ref={"y": true_med_treat, "label": "True median"})

    lab.status("Fitting Kaplan-Meier, log-rank, and Cox PH", 0.25)
    times, events, arm = make_survival_cohort(n=800, hazard_ratio=hazard_ratio, seed=42)

    for label, g in (("Control", 0), ("Treatment", 1)):
        mask = arm == g
        et, sv, _ = m.kaplan_meier(times[mask], events[mask])
        lab.point("km", label, 0.0, 1.0)
        stride = max(1, len(et) // 45)
        for k in range(0, len(et), stride):
            lab.point("km", label, float(et[k]), float(sv[k]))
        if len(et):
            lab.point("km", label, float(et[-1]), float(sv[-1]))

    t_mask = arm == 1
    et_tr, sv_tr, _ = m.kaplan_meier(times[t_mask], events[t_mask])
    km_med = _km_median(et_tr, sv_tr, np.max(times[t_mask]))
    naive_med = float(np.median(times[t_mask & (events == 1)]))
    naive_mean = float(np.mean(times[t_mask & (events == 1)]))
    rmst_20 = _km_rmst(et_tr, sv_tr, 20.0)
    censor_pct = 100.0 * float(np.mean(events[t_mask] == 0))

    chi2, p_lr = m.log_rank_test(times, events, arm)
    beta, hr_arr = m.cox_ph_fit(times, events, arm[:, None])
    cox_hr = float(hr_arr[0])

    lab.bar("med_cmp", "Kaplan-Meier median", km_med, "Median time")
    lab.bar("med_cmp", "Naive (drop censored)", naive_med, "Median time")

    # Sweep censoring window from light to heavy
    lab.status("Sweeping censoring severity", 0.65)
    windows = [(30.0, 60.0), (16.0, 38.0), (10.0, 26.0), (5.0, 22.0), (3.0, 14.0)]
    for idx, (lo_c, hi_c) in enumerate(windows):
        rng = np.random.default_rng(300 + idx)
        ev_t = rng.exponential(1.0 / (base_rate * hazard_ratio), size=400)
        c_t = rng.uniform(lo_c, hi_c, size=400)
        obs_t = np.minimum(ev_t, c_t)
        obs_e = (ev_t <= c_t).astype(np.int64)
        c_rate = 100.0 * float(np.mean(obs_e == 0))
        et_w, sv_w, _ = m.kaplan_meier(obs_t, obs_e)
        km_w = _km_median(et_w, sv_w, np.max(obs_t))
        nv_w = float(np.median(obs_t[obs_e == 1]))
        lab.point("censor_sweep", "Kaplan-Meier", c_rate, km_w)
        lab.point("censor_sweep", "Naive (drop censored)", c_rate, nv_w)

    lab.metric("Treatment KM median", round(km_med, 2), "time", f"true = {true_med_treat:.2f} ({censor_pct:.0f}% censored)")
    lab.metric("Naive uncensored median", round(naive_med, 2), "time", f"naive mean = {naive_mean:.2f} vs RMST(20) = {rmst_20:.2f}")
    lab.metric("Cox PH hazard ratio", round(cox_hr, 3), "", f"true HR = {hazard_ratio:.2f}, beta = {beta[0]:.3f}")
    lab.metric("Log-rank chi2", round(chi2, 2), "", f"p = {p_lr:.2e}")

    _real_data(m, lab)
    lab.answer("naive_median", round(naive_med, 2))
    lab.answer("cox_hr", round(cox_hr, 3))

    km_err = abs(km_med - true_med_treat)
    nv_err = abs(naive_med - true_med_treat)
    ok = (abs(cox_hr - hazard_ratio) < 0.18) and (km_err < nv_err / 2.0 or hazard_ratio <= 0.4)
    lab.goal(ok, f"Cox HR = {cox_hr:.3f} (true {hazard_ratio:.2f}); KM median err = {km_err:.2f} vs naive err = {nv_err:.2f}.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    H = load_heart()
    t, d, weak = H["time"], H["DEATH_EVENT"], (H["ejection_fraction"] <= 30).astype(np.int64)
    lab.chart("real_heart", "Real data: survival of 299 heart-failure patients by pumping strength", "days of follow-up", "share still alive (%)")
    at = {}
    for g, name in ((1, f"ejection fraction 30% or lower ({int(weak.sum())})"), (0, f"above 30% ({int((1 - weak).sum())})")):
        times, surv, _ = m.kaplan_meier(t[weak == g], d[weak == g])
        lab.point("real_heart", name, 0, 100.0)
        for a, s in zip(times, surv):
            lab.point("real_heart", name, float(a), 100.0 * float(s))
        at[g] = 100.0 * float(surv[times <= 200][-1])
    _, p = m.log_rank_test(t, d, weak)
    Z = np.column_stack([H[k] for k in ("ejection_fraction", "serum_creatinine", "age")])
    _, hr = m.cox_ph_fit(t, d, (Z - Z.mean(axis=0)) / Z.std(axis=0))
    lab.metric("Heart failure: alive at 200 days, weak hearts", at[1], "%", f"{at[0]:.0f}% for the others; log-rank p = {p:.1e}")
    lab.metric("Heart failure: hazard ratio per SD of creatinine", float(hr[1]), "", f"ejection fraction {hr[0]:.2f}, age {hr[2]:.2f}; associations, not treatment effects")
