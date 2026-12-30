import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaNet(nn.Module):
    """Linear attention with a fixed-size state S per head. `delta` and `decay` switch the two gates off for ablations."""

    def __init__(self, d_in, d_out, num_heads, delta=True, decay=True):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.delta, self.decay = delta, decay
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        self.W_gate = nn.Linear(d_in, d_out, bias=False)
        self.W_beta = nn.Linear(d_in, num_heads)   # write strength, one per head
        self.W_alpha = nn.Linear(d_in, num_heads)  # forgetting, one per head
        self.norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)
        self.state = None

    def reset_cache(self):
        self.state = None

    def scan(self, q, k, v, alpha, beta, S):
        """Recurrent Gated DeltaNet scan over time.
        Inputs:  q, k, v: (b, h, t, d);  alpha, beta: (b, h, t);  S: (b, h, d, d) [rows=v, cols=k].
        Per step after unbind(2): q_t, k_t, v_t: (b, h, d);  a, w: (b, h).
        Returns: (y: (b, h, t, d), final S: (b, h, d, d))."""
        outs = []
        for q_t, k_t, v_t, a, w in zip(q.unbind(2), k.unbind(2), v.unbind(2), alpha.unbind(2), beta.unbind(2)):
            # TODO: strictly in this order:
            # 1. Decay:  S = S * a[..., None, None]
            # 2. Error:  if self.delta: v_t = v_t - (S @ k_t[..., None])[..., 0]
            # 3. Write:  S = S + (w[..., None] * v_t)[..., None] * k_t[..., None, :]
            # 4. Read:   outs.append((S @ q_t[..., None])[..., 0])  (already below)
            raise NotImplementedError
            outs.append((S @ q_t[..., None])[..., 0])
        return torch.stack(outs, dim=2), S

    def forward(self, x, use_cache=False):
        b, t, _ = x.shape
        q, k, v = (w(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
                   for w in (self.W_query, self.W_key, self.W_value))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.W_beta(x)).transpose(1, 2)
        alpha = torch.sigmoid(self.W_alpha(x) + 4.0).transpose(1, 2)  # starts near 1: remember by default
        if not self.decay:
            alpha = torch.ones_like(alpha)

        S = self.state if use_cache and self.state is not None else x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
        y, S = self.scan(q, k, v, alpha, beta, S)
        if use_cache:
            self.state = S

        y = self.norm(y.transpose(1, 2)).reshape(b, t, self.d_out)
        return self.out_proj(y * F.silu(self.W_gate(x)))
