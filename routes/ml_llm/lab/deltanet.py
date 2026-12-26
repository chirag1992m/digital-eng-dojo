"""Parallel form of the gated delta rule, for training. The recurrence is a triangular linear system:
    u_s = beta_s * (v_s - sum_{r<s} A[s,r] (k_r.k_s) u_r)      y_t = sum_{s<=t} A[t,s] (k_s.q_t) u_s
with A[t,s] = product of alpha over s+1..t. Same numbers as the step-by-step scan, one solve instead of a loop.
(Yang et al. 2024, https://arxiv.org/abs/2406.06484, use the same idea in a blocked form.)"""
import torch


def parallel_scan(q, k, v, alpha, beta, delta=True):
    dt = q.dtype
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, beta = q.float(), k.float(), v.float(), beta.float()
        c = alpha.float().clamp_min(1e-6).log().cumsum(-1)
        A = (c[..., :, None] - c[..., None, :]).clamp(max=0).exp()
        u = beta[..., None] * v
        if delta:
            L = beta[..., None] * (k @ k.transpose(-1, -2)) * A
            u = torch.linalg.solve_triangular(L.tril(-1), u, upper=False, unitriangular=True)
        return (((q @ k.transpose(-1, -2)) * A).tril() @ u).to(dt)
