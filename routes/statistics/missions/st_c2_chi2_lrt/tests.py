import math
import numpy as np


def test_chi2_gof_die(m):
    """chi2_gof computes exact Pearson statistic, df, and p-value"""
    obs = [16, 18, 16, 14, 12, 12]
    exp = [14.6666667] * 6
    stat, df, p = m.chi2_gof(obs, exp)
    assert df == 5, f"expected df=5, got {df}"
    assert abs(stat - 2.0) < 1e-4, f"expected chi2=2.0, got {stat:.5f}"
    assert abs(p - 0.849145) < 1e-3, f"expected p~0.8491, got {p:.5f}"


def test_g_test_and_zero_bin(m):
    """g_test_gof matches 2*sum(O*log(O/E)), handles zero cells, and tracks chi2 on large counts"""
    stat_g, df_g, p_g = m.g_test_gof([0, 20, 30], [10, 20, 20])
    want = 2.0 * (20 * math.log(1.0) + 30 * math.log(1.5))
    assert df_g == 2, f"expected df=2, got {df_g}"
    assert abs(stat_g - want) < 1e-6, f"expected G={want:.6f}, got {stat_g:.6f}"
    assert p_g < 1e-5, f"expected tiny p-value, got {p_g}"

    # Close to Pearson chi2 for large samples near expected
    c_stat, _, _ = m.chi2_gof([1020, 980], [1000, 1000])
    g_stat, _, _ = m.g_test_gof([1020, 980], [1000, 1000])
    assert abs(c_stat - g_stat) < 0.01, f"for near-equal large counts G ({g_stat:.4f}) should closely match chi2 ({c_stat:.4f})"


def test_chi2_independence(m):
    """chi2_independence handles 2x2 and 2x3 tables accurately"""
    # Exact 2x2 table with strong association
    tbl = [[30, 70], [60, 40]]
    stat, df, p = m.chi2_independence(tbl)
    assert df == 1, f"2x2 table should have df=1, got {df}"
    assert abs(stat - 18.181818) < 1e-4, f"expected chi2=18.1818, got {stat:.5f}"
    assert p < 1e-4, f"expected p < 1e-4, got {p}"

    # 2x3 proportional table -> stat = 0, df = 2, p = 1
    tbl2 = [[10, 20, 30], [20, 40, 60]]
    stat2, df2, p2 = m.chi2_independence(tbl2)
    assert df2 == 2, f"2x3 table should have df=2, got {df2}"
    assert abs(stat2) < 1e-9 and abs(p2 - 1.0) < 1e-9, f"exact independence should give stat=0, p=1; got ({stat2}, {p2})"


def test_check_srm(m):
    """check_srm catches large-N 50.5/49.5 SRM, normalizes ratios, and ignores harmless noise"""
    # Severe SRM: 100,000 vs 98,000 on 50/50 split (chi2 ~ 20.2, p ~ 7e-6)
    is_srm, p, stat = m.check_srm([100_000, 98_000], [50, 50], alpha=0.001)
    assert is_srm is True, f"100k vs 98k on 50/50 must trigger SRM at alpha=0.001 (got p={p:.2e})"
    assert abs(stat - 20.20202) < 1e-3, f"expected chi2=20.202, got {stat:.4f}"

    # Healthy split on 3 arms with unnormalized ratios [1, 1, 2]
    is_srm_ok, p_ok, _ = m.check_srm([2510, 2495, 4995], [1, 1, 2], alpha=0.001)
    assert is_srm_ok is False and p_ok > 0.5, f"healthy 1:1:2 split should not trigger SRM (got p={p_ok:.4f})"
