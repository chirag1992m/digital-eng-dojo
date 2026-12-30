import numpy as np


def test_bonferroni(m):
    """Bonferroni scales p-values by M, caps at 1, and preserves order"""
    p = np.array([0.40, 0.008, 0.02, 0.001, 0.25])
    rej, adj = m.bonferroni(p, alpha=0.05)
    want_adj = np.array([1.0, 0.04, 0.10, 0.005, 1.0])
    assert rej.dtype == bool and rej.shape == p.shape, "reject must be a boolean array matching input shape"
    assert np.allclose(adj, want_adj), f"got {adj}, expected {want_adj}"
    assert np.array_equal(rej, np.array([False, True, False, True, False])), f"got {rej}"


def test_holm_dominates_bonferroni_and_stops(m):
    """Holm-Bonferroni rejects strictly more than Bonferroni and enforces step-down stopping"""
    # Unsorted input! Sorted: [0.01, 0.02, 0.04, 0.20], m=4, alpha=0.05
    # Bonferroni threshold = 0.0125 -> only 0.01 rejected.
    # Holm multipliers: 4*0.01=0.04, 3*0.02=0.06 (>0.05 -> stops!), 2*0.04=0.08, 1*0.20=0.20
    p1 = np.array([0.04, 0.01, 0.20, 0.02])
    r1, a1 = m.holm_bonferroni(p1, alpha=0.05)
    assert np.allclose(a1, [0.08, 0.04, 0.20, 0.06]), f"got {a1}"
    assert np.array_equal(r1, [False, True, False, False]), f"step-down should stop at p=0.02, got {r1}"

    # Case where Holm beats Bonferroni AND step-down cummax matters:
    # Sorted: [0.01, 0.015, 0.04], m=3 -> raw = [0.03, 0.03, 0.04] -> all 3 rejected!
    p2 = np.array([0.04, 0.015, 0.01])
    r2, a2 = m.holm_bonferroni(p2, alpha=0.05)
    rb, _ = m.bonferroni(p2, alpha=0.05)
    assert np.array_equal(rb, [False, True, True]), "Bonferroni should reject 2"
    assert np.array_equal(r2, [True, True, True]), f"Holm should reject all 3, got {r2}"
    assert np.allclose(a2, [0.04, 0.03, 0.03]), f"got {a2}"

    # Check step-down monotonicity: sorted [0.01, 0.03, 0.04], m=3 -> raw=[0.03, 0.06, 0.04] -> cummax=[0.03, 0.06, 0.06]
    p3 = np.array([0.04, 0.03, 0.01])
    r3, a3 = m.holm_bonferroni(p3, alpha=0.05)
    assert np.allclose(a3, [0.06, 0.06, 0.03]), f"missing cumulative max in Holm? got {a3}"
    assert np.array_equal(r3, [False, False, True]), f"must NOT reject 0.04 after failing 0.03, got {r3}"


def test_benjamini_hochberg_step_up_and_order(m):
    """Benjamini-Hochberg implements step-up right-to-left cummin and preserves original order"""
    # Classic step-up example: sorted [0.001, 0.022, 0.024, 0.50], m=4, q=0.05
    # Thresholds i/4 * 0.05 = [0.0125, 0.025, 0.0375, 0.05]
    # Raw m/i * p = [0.004, 0.044, 0.032, 0.50]
    # Right-to-left cummin -> [0.004, 0.032, 0.032, 0.50] -> first 3 rejected!
    p = np.array([0.50, 0.024, 0.001, 0.022])
    rej, qv = m.benjamini_hochberg(p, q=0.05)
    want_q = np.array([0.50, 0.032, 0.004, 0.032])
    assert np.allclose(qv, want_q, atol=1e-9), f"expected q-values {want_q}, got {qv}"
    assert np.array_equal(rej, [False, True, True, True]), f"expected [F, T, T, T], got {rej}"


def test_bh_step_up_pulls_earlier_p(m):
    """BH step-up rejects an earlier p-value even if it individually exceeds i/M*q when a later rank passes"""
    # Sorted: [0.014, 0.020, 0.80, 0.90], m=4, q=0.05
    # i=1 threshold 0.0125 (0.014 fails!), i=2 threshold 0.025 (0.020 passes -> BOTH i=1 and i=2 must be rejected!)
    p = np.array([0.80, 0.014, 0.90, 0.020])
    rej, qv = m.benjamini_hochberg(p, q=0.05)
    assert np.array_equal(rej, [False, True, False, True]), f"BH step-up must reject rank 1 too, got {rej}"
    assert abs(qv[1] - 0.040) < 1e-9 and abs(qv[3] - 0.040) < 1e-9, f"expected q=0.040 for both, got {qv}"
