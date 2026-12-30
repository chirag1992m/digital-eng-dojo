import numpy as np


def test_shapes_monotone_and_counts(m):
    """All three algorithms return monotone cumulative regret of length T and arm counts summing to T"""
    probs = np.array([0.2, 0.5, 0.8])
    T = 200
    for name, fn in (
        ("eps_greedy", lambda: m.run_eps_greedy(probs, T, eps=0.1, seed=0)),
        ("ucb1", lambda: m.run_ucb1(probs, T, c=1.0, seed=0)),
        ("thompson", lambda: m.run_thompson_beta(probs, T, seed=0)),
    ):
        reg, cnt = fn()
        assert reg.shape == (T,), f"{name}: expected regret shape ({T},), got {reg.shape}"
        assert cnt.shape == (3,), f"{name}: expected counts shape (3,), got {cnt.shape}"
        assert int(np.sum(cnt)) == T, f"{name}: arm counts sum to {np.sum(cnt)}, expected {T}"
        assert np.all(np.diff(reg) >= -1e-12), f"{name}: cumulative regret must be non-decreasing"
        # Exact pseudo-regret conservation: sum_i count[i] * (p* - p_i) == final regret
        want_final = float(np.dot(cnt, np.max(probs) - probs))
        assert abs(reg[-1] - want_final) < 1e-8, f"{name}: final regret {reg[-1]:.4f} != sum count_i * gap_i ({want_final:.4f})"


def test_ucb1_plays_every_arm_and_converges(m):
    """run_ucb1 pulls every arm at least once and focuses on the best arm"""
    probs = np.array([0.1, 0.3, 0.85])
    reg, cnt = m.run_ucb1(probs, 500, c=0.8, seed=1)
    assert np.all(cnt >= 1), f"UCB1 must explore every arm at least once, got counts {cnt}"
    assert cnt[2] > 380, f"UCB1 should concentrate pulls on arm 2 (p=0.85), got counts {cnt}"


def test_thompson_beats_eps_greedy_regret(m):
    """Thompson sampling achieves much lower regret than constant eps-greedy over 1500 rounds"""
    probs = np.array([0.15, 0.30, 0.45, 0.70])
    T = 1500
    eps_regs = [m.run_eps_greedy(probs, T, eps=0.2, seed=s)[0][-1] for s in range(15)]
    ts_regs = [m.run_thompson_beta(probs, T, seed=s)[0][-1] for s in range(15)]
    ucb_regs = [m.run_ucb1(probs, T, c=0.7, seed=s)[0][-1] for s in range(15)]
    assert np.mean(ts_regs) < 0.45 * np.mean(eps_regs), f"TS ({np.mean(ts_regs):.1f}) should far beat eps-greedy ({np.mean(eps_regs):.1f})"
    assert np.mean(ucb_regs) < 0.65 * np.mean(eps_regs), f"UCB1 ({np.mean(ucb_regs):.1f}) should beat eps-greedy ({np.mean(eps_regs):.1f})"


def test_eps_greedy_explores_suboptimal_linearly(m):
    """run_eps_greedy with eps=0.2 keeps exploring suboptimal arms"""
    probs = np.array([0.1, 0.9])
    reg, cnt = m.run_eps_greedy(probs, 1000, eps=0.2, seed=2)
    # Expected pulls on arm 0 from uniform 0.2 exploration ≈ 0.2 * 0.5 * 1000 = 100
    assert 60 <= cnt[0] <= 160, f"with eps=0.2 on 2 arms, expected ~100 pulls on arm 0, got {cnt[0]}"
