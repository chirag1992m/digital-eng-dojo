"""Host model and data for act 6, beyond text. Two real datasets (Fashion-MNIST, ETTh1), four generators."""
import csv, gzip, math, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
from .harness import WORK
from .train import autocast


# ---- model: the GPT block without the causal mask ----
class EncoderBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class Encoder(nn.Module):
    """mask: None (everybody sees everybody) or a boolean matrix, True = may attend."""

    def __init__(self, dim=128, layers=4, heads=4):
        super().__init__()
        self.blocks, self.norm = nn.ModuleList(EncoderBlock(dim, heads) for _ in range(layers)), nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        for b in self.blocks:
            x = b(x, mask)
        return self.norm(x)


def fit(params, step_loss, steps, device, lr=1e-3, wd=0.05, on_step=None, every=None):
    """AdamW, warmup, cosine. step_loss(s) returns the loss of one fresh batch."""
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    w, every = max(1, steps // 20), every or max(1, steps // 10)
    for s in range(steps):
        f = (s + 1) / w if s < w else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, steps - w)))
        for g in opt.param_groups:
            g["lr"] = lr * f
        with autocast(device):
            loss = step_loss(s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if on_step and ((s + 1) % every == 0):
            on_step(s + 1, loss.item())


def download(name, url, lab=None, note=""):
    out = WORK / "cache" / name
    if not out.exists():
        if lab:
            lab.status(f"Downloading {note or name} (first run only)")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as r:
            tmp.write_bytes(r.read())
        tmp.replace(out)
    return out


# ---- images ----
FASHION = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
_FM = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/"


def fashion(device, lab=None):
    """(train images, train labels, test images, test labels); images (n, 1, 28, 28), roughly unit scale."""
    def idx(name, head):
        raw = gzip.decompress(download("fashion-" + name, _FM + name, lab, "Fashion-MNIST, 30 MB").read_bytes())
        return torch.frombuffer(bytearray(raw[head:]), dtype=torch.uint8)
    out = []
    for split in ("train", "t10k"):
        out += [(idx(f"{split}-images-idx3-ubyte.gz", 16).view(-1, 1, 28, 28).float() / 255 - 0.286).div(0.353).to(device),
                idx(f"{split}-labels-idx1-ubyte.gz", 8).long().to(device)]
    return out


# ---- scenes: a 4 x 4 board with two objects, as a picture and as words ----
COLORS, SHAPES = ["red", "green", "blue", "yellow"], ["square", "disc", "cross", "ring"]
RGB = torch.tensor([[1, .15, .15], [.1, .8, .2], [.2, .35, 1], [1, .85, .1]])
EMPTY, IMAGE, ASK_LEFT_COLOR, ASK_LEFT_SHAPE, ASK_RIGHT_COLOR, ASK_RIGHT_SHAPE = 16, 17, 18, 19, 20, 21
ANSWER0, SCENE_VOCAB = 22, 30        # answers: 22-25 colours, 26-29 shapes


def scene_word(i):
    if i < 16:
        return COLORS[i // 4] + " " + SHAPES[i % 4]
    if i >= ANSWER0:
        return (COLORS + SHAPES)[i - ANSWER0]
    return {16: ".", 17: "<image>", 18: "colour left?", 19: "shape left?", 20: "colour right?", 21: "shape right?"}[i]


def scenes(n, device):
    """Returns images (n, 3, 32, 32), words (n, 16) with one word per cell, question (n,), answer (n,)."""
    d = device
    cols = torch.rand(n, 4, device=d).argsort(1)[:, :2].sort(1).values        # the two objects never share a column
    cell = torch.randint(4, (n, 2), device=d) * 4 + cols
    color, shape = torch.randint(4, (n, 2), device=d), torch.randint(4, (n, 2), device=d)
    words = torch.full((n, 16), EMPTY, device=d).scatter(1, cell, color * 4 + shape)
    yy, xx = torch.meshgrid(torch.arange(32, device=d), torch.arange(32, device=d), indexing="ij")
    img = torch.rand(n, 3, 32, 32, device=d) * 0.25
    for o in range(2):
        jit = torch.randint(-1, 2, (n, 2), device=d)
        cy, cx = (cell[:, o] // 4) * 8 + 3.5 + jit[:, 0], (cell[:, o] % 4) * 8 + 3.5 + jit[:, 1]
        dy, dx = (yy[None] - cy[:, None, None]).abs(), (xx[None] - cx[:, None, None]).abs()
        r = (dy ** 2 + dx ** 2).sqrt()
        masks = torch.stack([(dy < 3) & (dx < 3), r < 3.6, ((dy < 1) | (dx < 1)) & (dy < 3.6) & (dx < 3.6), (r < 3.8) & (r > 1.9)], 1)
        m = masks[torch.arange(n, device=d), shape[:, o]][:, None]
        img = torch.where(m, RGB.to(d)[color[:, o]][:, :, None, None], img)
    q = torch.randint(4, (n,), device=d)
    side = q // 2
    pick = lambda t: t.gather(1, side[:, None])[:, 0]
    ans = torch.where(q % 2 == 0, pick(color), 4 + pick(shape)) + ANSWER0
    return img * 2 - 1, words, q + ASK_LEFT_COLOR, ans


# ---- time series ----
def ett(device, lab=None):
    """ETTh1: two years of hourly readings from a power transformer, 7 channels. Usual split: 12, 4 and 4 months."""
    f = download("ETTh1.csv", "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv", lab, "ETTh1, 2.6 MB")
    rows = list(csv.reader(f.open()))
    x = torch.tensor([[float(v) for v in r[1:]] for r in rows[1:]], device=device).T    # (7, hours)
    m = 30 * 24
    mu, sd = x[:, :12 * m].mean(1, keepdim=True), x[:, :12 * m].std(1, keepdim=True)
    x = (x - mu) / sd
    return x[:, :12 * m], x[:, 12 * m:16 * m], x[:, 16 * m:20 * m], rows[0][1:]


# ---- tables: random small worlds ----
def tables(n_tasks, rows, feats, device, kind="mixed"):
    """Binary classification tables. Each table has its own hidden rule: a random small network, or a few random splits."""
    d = device
    x = torch.randn(n_tasks, rows, feats, device=d)
    x = torch.where(torch.rand(n_tasks, 1, feats, device=d) < 0.3, x.sign() * x.abs().sqrt(), x)
    used = (torch.rand(n_tasks, 1, feats, device=d) < 0.7).float()                      # some columns are noise
    h = 16
    net = torch.tanh((x * used) @ torch.randn(n_tasks, feats, h, device=d) * 1.2 + torch.randn(n_tasks, 1, h, device=d))
    a = (net @ torch.randn(n_tasks, h, 1, device=d))[..., 0]
    cols, cut = torch.randint(feats, (n_tasks, 3), device=d), torch.randn(n_tasks, 1, 3, device=d) * 0.7
    bits = (x.gather(2, cols[:, None].expand(-1, rows, -1)) > cut).long()
    leaf = torch.randn(n_tasks, 8, device=d).gather(1, bits[..., 0] * 4 + bits[..., 1] * 2 + bits[..., 2])
    use_net = torch.rand(n_tasks, 1, device=d) < (0.5 if kind == "mixed" else 1.0 if kind == "net" else 0.0)
    s = torch.where(use_net, a, leaf + 0.01 * a)
    y = (s > s.median(1, keepdim=True).values).long()
    flip = torch.rand(n_tasks, rows, device=d) < 0.03
    scale, shift = torch.exp(torch.randn(n_tasks, 1, feats, device=d) * 1.5), torch.randn(n_tasks, 1, feats, device=d) * 5
    return x * scale + shift, torch.where(flip, 1 - y, y)                                # units differ per column


# ---- 3D shapes ----
SOLIDS = ["ball", "box", "cylinder", "cone", "torus", "tetrahedron", "capsule", "stairs"]


def _unit(n, p, d, dim=3):
    v = torch.randn(n, p, dim, device=d)
    return v / v.norm(dim=-1, keepdim=True)


def _tri(a, b, c, n, p, d):
    u, v = torch.rand(n, p, 1, device=d), torch.rand(n, p, 1, device=d)
    s = u.sqrt()
    return (1 - s) * a + s * (1 - v) * b + s * v * c


def solids(n, points, device, noise=0.02):
    """Point clouds sampled from the surface of 8 solids, standing upright, with random proportions. (n, points, 3), labels."""
    d, p = device, points
    y = torch.randint(8, (n,), device=d)
    th, u, w = torch.rand(n, p, device=d) * 2 * math.pi, torch.rand(n, p, device=d), torch.rand(n, p, device=d)
    c, s = th.cos(), th.sin()
    ball = _unit(n, p, d)
    q = torch.rand(n, p, 3, device=d) * 2 - 1
    ax = torch.randint(3, (n, p, 1), device=d)
    box = q.scatter(2, ax, torch.where(torch.rand(n, p, 1, device=d) < 0.5, -1.0, 1.0))
    cap = w < 0.35
    r = torch.where(cap, u.sqrt(), torch.ones_like(u))
    cyl = torch.stack([r * c, r * s, torch.where(cap, (u * 1e4 % 1 < 0.5) * 2.0 - 1, 2 * u - 1)], -1)
    rc = u.sqrt()
    cone = torch.stack([rc * c, rc * s, torch.where(w < 0.3, -torch.ones_like(u), 1 - 2 * rc)], -1)
    ph = w * 2 * math.pi
    tor = torch.stack([(1 + 0.4 * ph.cos()) * c, (1 + 0.4 * ph.cos()) * s, 0.4 * ph.sin()], -1)
    V = torch.tensor([[1., 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], device=d)
    F4 = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], device=d)[torch.randint(4, (n, p), device=d)]
    tet = _tri(V[F4[..., 0]], V[F4[..., 1]], V[F4[..., 2]], n, p, d)
    capz = ball * 0.6
    capsule = torch.where((w < 0.5)[..., None], capz + torch.stack([0 * u, 0 * u, capz[..., 2].sign() * 0.7], -1),
                          torch.stack([0.6 * c, 0.6 * s, (2 * u - 1) * 0.7], -1))
    st = (q[..., 0] + 1) * 1.5
    tread = torch.stack([q[..., 0], q[..., 1], st.floor() * 2 / 3 - 0.33], -1)
    k = torch.randint(3, (n, p), device=d).float()
    riser = torch.stack([k * 2 / 3 - 1, q[..., 1], (k - 1) * 2 / 3 - 0.33 + (q[..., 2] + 1) / 3], -1)
    stairs = torch.where((w < 0.6)[..., None], tread, riser)
    x = torch.stack([ball, box, cyl, cone, tor, tet, capsule, stairs], 1)[torch.arange(n, device=d), y]
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 3, device=d)) + noise * torch.randn(n, p, 3, device=d)
    a = torch.rand(n, device=d) * 2 * math.pi                                             # any heading, but upright
    return x @ spin(a) * (0.3 + 3 * torch.rand(n, 1, 1, device=d)) + torch.randn(n, 1, 3, device=d) * 3, y


def spin(a):
    """Rotation about the vertical axis."""
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([a.cos(), -a.sin(), z, a.sin(), a.cos(), z, z, z, o], -1).view(-1, 3, 3)


def tumble(n, device):
    """Random rotation in all directions."""
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, device=device))
    q = q * torch.diagonal(r, dim1=1, dim2=2).sign()[:, None, :]
    return q * torch.where(torch.det(q) < 0, -1.0, 1.0)[:, None, None]


# ---- a toy planet ----
class Planet:
    """Heat carried by winds on a sphere, 32 latitudes x 64 longitudes. The winds are a jet plus travelling waves.
    State (3, 32, 64): temperature anomaly, eastward wind, northward wind. One step is 6 toy hours."""
    H, W = 32, 64

    def __init__(self, device):
        self.d = device
        self.lat = (torch.arange(self.H, device=device) + 0.5) / self.H * math.pi - math.pi / 2
        self.lon = torch.arange(self.W, device=device) / self.W * 2 * math.pi

    def run(self, n, steps, spinup=8):
        """(n, steps, 3, 32, 64), standardised per variable."""
        d, L, lo = self.d, self.lat[None, None, :, None], self.lon[None, None, None, :]
        m = torch.arange(1, 6, device=d).view(1, 5, 1, 1).float()
        amp, ph = (0.4 + torch.rand(n, 5, 1, 1, device=d)) * 0.05, torch.rand(n, 5, 1, 1, device=d) * 2 * math.pi
        jet = (0.10 + 0.06 * torch.rand(n, 1, 1, device=d)) * torch.sin(2 * self.lat)[None, :, None] ** 2
        T = self._heat(n)
        out = []
        for t in range(spinup + steps):
            arg = m * lo + ph - (0.12 - 0.10 / m) * m * t * 0.6                          # long waves lag, short ones race
            env = torch.cos(L) ** 2
            v = (amp * env * torch.cos(arg)).sum(1)
            u = jet + (amp * torch.sin(2 * L) * torch.sin(arg) * 0.8).sum(1)
            if t >= spinup:
                out.append(torch.stack([T, u * 9, v * 9], 1))
            T = self._move(T, u, v)
        x = torch.stack(out, 1)
        x[:, :, 0] = x[:, :, 0] / 0.8
        return x

    def _heat(self, n):
        g = torch.zeros(n, self.H, self.W, device=self.d)
        for _ in range(12):
            la, lo = torch.asin(torch.rand(n, 1, 1, device=self.d) * 2 - 1), torch.rand(n, 1, 1, device=self.d) * 2 * math.pi
            cosd = la.sin() * self.lat.sin()[None, :, None] + la.cos() * self.lat.cos()[None, :, None] * torch.cos(self.lon[None, None] - lo)
            g += torch.randn(n, 1, 1, device=self.d) * 1.6 * torch.exp((cosd - 1) * 14)
        return g

    def _move(self, T, u, v):
        """Semi-Lagrangian: look up where the air came from."""
        n = T.shape[0]
        lat, lon = self.lat[None, :, None] - v, self.lon[None, None] - u / self.lat.cos().clamp_min(0.15)[None, :, None]
        over = lat.abs() > math.pi / 2
        lon = torch.where(over, lon + math.pi, lon)
        lat = torch.where(over, lat.sign() * math.pi - lat, lat)
        P = torch.cat([T[:, :1].roll(self.W // 2, -1), T, T[:, -1:].roll(self.W // 2, -1)], 1)
        y, x = (lat + math.pi / 2) / math.pi * self.H - 0.5 + 1, (lon / (2 * math.pi) * self.W) % self.W
        y0, x0 = y.floor().clamp(0, self.H), x.floor()
        fy, fx, i, j = y - y0, x - x0, y0.long(), x0.long() % self.W
        b = torch.arange(n, device=self.d)[:, None, None]
        g = lambda a, c: P[b, a, c % self.W]
        return (1 - fy) * ((1 - fx) * g(i, j) + fx * g(i, j + 1)) + fy * ((1 - fx) * g(i + 1, j) + fx * g(i + 1, j + 1))
