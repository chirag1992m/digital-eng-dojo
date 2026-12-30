import math
import numpy as np


def test_entropy_identities(m):
    """entropy handles uniform, deterministic, zeros, and base changes"""
    assert abs(m.entropy([0.5, 0.5]) - 1.0) < 1e-12
    assert abs(m.entropy([0.25, 0.25, 0.25, 0.25]) - 2.0) < 1e-12
    assert abs(m.entropy([1.0, 0.0, 0.0]) - 0.0) < 1e-12, "0 * log(0) must be 0, not NaN"
    assert abs(m.entropy([0.5, 0.5], base=math.e) - math.log(2.0)) < 1e-12


def test_cross_entropy_and_kl_decomposition(m):
    """H(P, Q) = H(P) + KL(P || Q), KL is asymmetric, and support mismatch returns inf"""
    p = np.array([0.8, 0.2])
    q = np.array([0.3, 0.7])
    h = m.entropy(p)
    ce = m.cross_entropy(p, q)
    kl = m.kl_divergence(p, q)
    assert abs((h + kl) - ce) < 1e-12, f"H(P) + KL(P||Q) = {h + kl} != H(P,Q) = {ce}"
    assert abs(m.kl_divergence(p, p)) < 1e-12
    assert abs(m.kl_divergence(p, q) - m.kl_divergence(q, p)) > 1e-3, "KL must not be symmetric"
    assert math.isinf(m.kl_divergence([0.5, 0.5], [1.0, 0.0])), "KL(P||Q) must be inf when p_i > 0 and q_i == 0"
    assert math.isinf(m.cross_entropy([0.5, 0.5], [1.0, 0.0]))
    # Zero in P where Q is zero is valid!
    assert abs(m.kl_divergence([1.0, 0.0], [1.0, 0.0])) < 1e-12


def test_js_divergence_properties(m):
    """js_divergence is symmetric, finite on disjoint support, and bounded by 1 bit"""
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.1, 0.3, 0.6])
    assert abs(m.js_divergence(p, q) - m.js_divergence(q, p)) < 1e-12, "JS divergence must be symmetric"
    disjoint = m.js_divergence([1.0, 0.0], [0.0, 1.0])
    assert abs(disjoint - 1.0) < 1e-12, f"disjoint distributions must have JSD = 1 bit, got {disjoint}"


def test_mutual_information(m):
    """mutual_information is 0 for independent variables and equals H(X) for deterministic mapping"""
    px = np.array([0.2, 0.5, 0.3])
    py = np.array([0.4, 0.6])
    indep = np.outer(px, py)
    assert abs(m.mutual_information(indep)) < 1e-12, "independent variables must have 0 MI"
    diag = np.diag([0.25, 0.25, 0.25, 0.25])
    assert abs(m.mutual_information(diag) - 2.0) < 1e-12, "identical 4-state variables must share 2 bits"
    # Asymmetric joint table with zero cells
    j = np.array([[0.25, 0.25, 0.0], [0.0, 0.25, 0.25]])
    mi = m.mutual_information(j)
    # H(X)=1, H(X|Y) = 0.25*0 + 0.5*1 + 0.25*0 = 0.5 -> MI = 0.5 bits
    assert abs(mi - 0.5) < 1e-12, f"expected 0.5 bits, got {mi}"
