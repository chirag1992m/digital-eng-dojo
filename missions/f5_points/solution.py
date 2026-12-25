import torch


def center_and_scale(xyz):
    """(b, n, 3). Move the centre to the origin, then divide by the largest distance from it. One scale for all three axes."""
    xyz = xyz - xyz.mean(dim=1, keepdim=True)
    radius = xyz.norm(dim=-1).amax(dim=1)
    return xyz / radius[:, None, None].clamp_min(1e-6)


def farthest_points(xyz, k):
    """Indices (b, k). Start with point 0, then always add the point farthest from everything chosen so far."""
    b, n, _ = xyz.shape
    rows = torch.arange(b, device=xyz.device)
    chosen = torch.zeros(b, k, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)  # distance to the nearest chosen point
    last = chosen[:, 0]
    for i in range(1, k):
        dist = torch.minimum(dist, (xyz - xyz[rows, last][:, None]).pow(2).sum(-1))
        last = dist.argmax(dim=1)
        chosen[:, i] = last
    return chosen


def group(xyz, centers, k):
    """The k nearest points of each centre, in coordinates relative to it. centers (b, c, 3) -> (b, c, k, 3)."""
    idx = torch.cdist(centers, xyz).topk(k, dim=-1, largest=False).indices
    rows = torch.arange(xyz.shape[0], device=xyz.device)[:, None, None]
    return xyz[rows, idx] - centers[:, :, None]


def pool(features):
    """(b, c, k, d) -> (b, c, d), a result that does not depend on the order of the k points."""
    return features.amax(dim=2)
