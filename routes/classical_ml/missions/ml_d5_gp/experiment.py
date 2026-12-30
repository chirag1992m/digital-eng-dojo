import numpy as np
from cml_lab.real import load_bike
from cml_lab.utils import rmse

NOISE = 0.05
START, HOURS, N_OBS = 3000, 240, 60


def _temperature():
    """Ten days of real hourly temperature in Washington DC: 60 random readings kept, plus a simulated 36-hour outage."""
    B = load_bike()
    hr = B["hr"]
    clock = 24.0 * np.cumsum(np.r_[0.0, np.diff(hr) < 0]) + hr
    t = clock[START:START + HOURS] - clock[START] + hr[START]
    temp = 41.0 * B["temp"][START:START + HOURS]
    gap = (t > 108.0) & (t < 144.0)
    seen = np.sort(np.random.default_rng(0).choice(np.where(~gap)[0], N_OBS, replace=False))
    hidden = np.setdiff1d(np.arange(len(t)), seen)
    return t[:, None], temp, seen, hidden[~gap[hidden]], hidden[gap[hidden]]


def run(m, lab, lengthscale=5.0):
    ls = float(lengthscale)
    T, temp, seen, between, outage = _temperature()
    mean, sd = float(np.mean(temp[seen])), float(np.std(temp[seen]))
    X, y = T[seen], (temp[seen] - mean) / sd

    lab.status("Filling in ten days of real temperature from 60 readings", 0.2)
    mu, var = m.gp_posterior(X, y, T, lengthscale=ls, noise_var=NOISE)
    band = 2.0 * np.sqrt(var + NOISE)
    lab.chart("fit", f"Real data: DC temperature from 60 readings, simulated outage at hours 108-144 (lengthscale {ls:g} h)", "hour", "temperature (°C)")
    for i in range(0, len(T), 2):
        h = float(T[i, 0])
        lab.point("fit", "actual", h, temp[i])
        lab.point("fit", "GP mean", h, mean + sd * mu[i])
        lab.point("fit", "upper 2σ", h, mean + sd * (mu[i] + band[i]))
        lab.point("fit", "lower 2σ", h, mean + sd * (mu[i] - band[i]))

    lab.status("Sweeping the lengthscale", 0.6)
    lab.chart("lml", "Evidence from the 60 readings alone", "lengthscale (hours)", "log marginal likelihood", logx=True)
    lab.chart("err", "Error on hidden hours between readings", "lengthscale (hours)", "RMSE (°C)", logx=True)
    lab.chart("cover", "Hidden temperatures that fall inside the 2σ band", "lengthscale (hours)", "coverage (%)", logx=True,
              ref={"y": 95.0, "label": "95% promised"})
    hidden = np.r_[between, outage]
    grid = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0)
    lml, err, cover = {}, {}, {}
    for l in grid:
        p, v = m.gp_posterior(X, y, T, lengthscale=l, noise_var=NOISE)
        inside = np.abs(temp - mean - sd * p) <= 2.0 * sd * np.sqrt(v + NOISE)
        lml[l] = m.gp_log_marginal_likelihood(X, y, l, 1.0, NOISE)
        err[l] = rmse(temp[between], mean + sd * p[between])
        cover[l] = 100.0 * float(np.mean(inside[hidden]))
        lab.point("lml", "log marginal likelihood", l, lml[l])
        lab.point("err", "RMSE", l, err[l])
        lab.point("cover", "coverage", l, cover[l])
    best = max(lml, key=lml.get)

    near = float(np.mean(sd * np.sqrt(var[between])))
    far = float(np.mean(sd * np.sqrt(var[outage])))
    e_far = rmse(temp[outage], mean + sd * mu[outage])
    lab.metric(f"RMSE between readings (lengthscale {ls:g} h)", rmse(temp[between], mean + sd * mu[between]), "°C", f"predicting the mean gives {float(np.std(temp[between])):.2f}")
    lab.metric("Uncertainty during the outage", far, "°C", f"{near:.2f} between readings; outage RMSE {e_far:.2f}")
    lab.metric("Lengthscale chosen by likelihood", best, "h", f"RMSE {err[best]:.2f} °C, coverage {cover[best]:.0f}%")
    lab.metric("2σ coverage at 24 h", cover[24.0], "%", f"RMSE {err[24.0]:.2f} °C")

    lab.answer("best_ls", best)
    lab.answer("cover_24", cover[24.0])
    ok = 2.0 <= best <= 8.0 and err[best] < 1.25 * min(err.values()) and cover[best] >= 90.0 and cover[24.0] < 70.0
    lab.goal(ok, f"Likelihood picks {best:g} h: RMSE {err[best]:.2f} °C (best possible {min(err.values()):.2f}), coverage {cover[best]:.0f}%; at 24 h coverage is {cover[24.0]:.0f}%.")
