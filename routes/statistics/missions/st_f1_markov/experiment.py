import numpy as np
from stat_lab.real import load_bike


def make_prism_chain():
    """6-state well-connected prism: two triangles {0,1,2} and {3,4,5} with three 0.25 bridges."""
    P = np.zeros((6, 6), dtype=np.float64)
    for base in (0, 3):
        for i in range(3):
            P[base + i, base + i] = 0.25
            for j in range(3):
                if i != j:
                    P[base + i, base + j] = 0.25
    for i in range(3):
        P[i, i + 3] = 0.25
        P[i + 3, i] = 0.25
    return P


def make_bottleneck_chain(bridge_p):
    """6-state metastable chain: two triangles {0,1,2} and {3,4,5} linked only by 2 <-> 3."""
    P = np.zeros((6, 6), dtype=np.float64)
    for base in (0, 3):
        for i in range(3):
            P[base + i, base + i] = 0.40
            for j in range(3):
                if i != j:
                    P[base + i, base + j] = 0.30
    P[2, 2] = 0.40 - bridge_p
    P[3, 3] = 0.40 - bridge_p
    P[2, 3] = bridge_p
    P[3, 2] = bridge_p
    return P


def mixing_curve(m, P, pi, max_steps=160):
    p = np.zeros(P.shape[0], dtype=np.float64)
    p[0] = 1.0
    tvs = []
    for _ in range(max_steps + 1):
        tvs.append(m.total_variation(p, pi))
        p = p @ P
    return np.array(tvs, dtype=np.float64)


def run(m, lab, bridge_p=0.05):
    lab.status("Building well-connected and bottlenecked chains", 0.15)
    P_fast = make_prism_chain()
    P_slow = make_bottleneck_chain(float(bridge_p))

    pi_fast = m.stationary_distribution(P_fast)
    pi_slow = m.stationary_distribution(P_slow)
    gap_fast = m.spectral_gap(P_fast)
    gap_slow = m.spectral_gap(P_slow)
    lam2_fast = 1.0 - gap_fast
    lam2_slow = 1.0 - gap_slow

    max_steps = 400 if bridge_p <= 0.02 else 140
    lab.status("Simulating TV distance decay and hitting times", 0.5)
    tv_fast = mixing_curve(m, P_fast, pi_fast, max_steps)
    tv_slow = mixing_curve(m, P_slow, pi_slow, max_steps)

    def first_below(tvs, eps=0.05):
        idx = np.where(tvs <= eps)[0]
        return int(idx[0]) if len(idx) else len(tvs) - 1

    t_mix_fast = first_below(tv_fast, 0.05)
    t_mix_slow = first_below(tv_slow, 0.05)

    h_fast = m.expected_hitting_times(P_fast, [5])
    h_slow = m.expected_hitting_times(P_slow, [5])

    lab.chart("tv", f"Total variation distance to stationary (bridge_p = {bridge_p})",
              "step t", "TV(p_t, π)", logy=True, ref={"y": 0.05, "label": "mixing target"})
    stride = 4 if max_steps > 200 else 2
    for t in range(0, max_steps + 1, stride):
        if tv_fast[t] > 1e-5:
            lab.point("tv", "well-connected prism", t, float(tv_fast[t]))
        if tv_slow[t] > 1e-5:
            lab.point("tv", f"bottlenecked (p={bridge_p})", t, float(tv_slow[t]))
        bound = 0.5 * (lam2_slow ** t)
        if bound > 1e-5:
            lab.point("tv", "0.5 · |λ₂|ᵗ theory", t, float(bound))

    lab.chart("hit", "Expected hitting time to state 5 (in cluster B)",
              "starting state", "expected steps", kind="bar")
    for s in range(5):
        lab.bar("hit", f"state {s}", float(h_fast[s]), "well-connected prism")
        lab.bar("hit", f"state {s}", float(h_slow[s]), f"bottlenecked (p={bridge_p})")

    lab.chart("sweep", "How bottleneck probability controls spectral gap",
              "bridge_p", "spectral gap 1 - |λ₂|", logx=True)
    for bp in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.25):
        g = m.spectral_gap(make_bottleneck_chain(bp))
        lab.point("sweep", "bottlenecked chain", bp, g)

    lab.metric("Spectral gap (prism)", gap_fast, "", f"|λ₂| = {lam2_fast:.3f}")
    lab.metric("Spectral gap (bottleneck)", gap_slow, "", f"|λ₂| = {lam2_slow:.4f}")
    lab.metric("Mixing time (prism)", t_mix_fast, "steps", "TV ≤ 0.05 from state 0")
    lab.metric("Mixing time (bottleneck)", t_mix_slow, "steps", f"{t_mix_slow / max(1, t_mix_fast):.1f}× slower")
    lab.metric("Hitting time 0 → 5 (bottleneck)", float(h_slow[0]), "steps", f"vs {h_fast[0]:.1f} in prism")

    _real_data(m, lab)
    lab.answer("gap_bottle", gap_slow)
    lab.answer("t_mix_bottle", t_mix_slow)
    lab.goal(
        gap_slow < 0.15 and t_mix_slow > 5 * t_mix_fast,
        f"Bottleneck gap = {gap_slow:.4f}, mixing time = {t_mix_slow} steps ({t_mix_slow / max(1, t_mix_fast):.1f}× slower than prism).",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    B = load_bike()
    w = np.minimum(B["weathersit"].astype(np.int64) - 1, 2)
    later = w[B["yr"] == 1]
    w = w[B["yr"] == 0]
    P = np.zeros((3, 3))
    np.add.at(P, (w[:-1], w[1:]), 1.0)
    P /= P.sum(axis=1, keepdims=True)
    pi = m.stationary_distribution(P)
    seen = np.bincount(later, minlength=3) / len(later)
    lab.chart("real_weather", "Real data: Washington DC weather as a Markov chain (fitted on 2011, forecast starting from rain)", "hours ahead", "probability")
    names, p = ("clear", "misty", "rain or snow"), np.array([0.0, 0.0, 1.0])
    for h in range(0, 37):
        for name, v in zip(names, p):
            lab.point("real_weather", name, h, float(v))
        p = p @ P
    hit = m.expected_hitting_times(P, [2])
    lab.metric("Weather: long-run share of clear hours", 100.0 * float(pi[0]), "%", f"2012 had {100 * seen[0]:.1f}%; total variation distance {m.total_variation(pi, seen):.3f}")
    lab.metric("Weather: expected hours from clear sky to rain", float(hit[0]), "hours", f"spectral gap {m.spectral_gap(P):.3f}")
