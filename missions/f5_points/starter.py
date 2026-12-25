import torch


def center_and_scale(xyz):
    """(b, n, 3). Move the centre to the origin, then divide by the largest distance from it. One scale for all three axes."""
    # TODO 1
    raise NotImplementedError


def farthest_points(xyz, k):
    """Indices (b, k). Start with point 0, then always add the point farthest from everything chosen so far."""
    b, n, _ = xyz.shape
    rows = torch.arange(b, device=xyz.device)
    chosen = torch.zeros(b, k, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)  # distance to the nearest chosen point
    # TODO 2: k - 1 rounds. Update dist with the newest point only, then take the largest entry.
    raise NotImplementedError


def group(xyz, centers, k):
    """The k nearest points of each centre, in coordinates relative to it. centers (b, c, 3) -> (b, c, k, 3)."""
    # TODO 3
    raise NotImplementedError


def pool(features):
    """(b, c, k, d) -> (b, c, d), a result that does not depend on the order of the k points."""
    # TODO 4
    raise NotImplementedError
