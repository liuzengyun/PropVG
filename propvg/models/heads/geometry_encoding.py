"""Shared short-side-normalized direction/distance geometry (no parameters)."""
import torch


def geometry_dimension(mode):
    if mode not in ("legacy", "direction_distance"):
        raise ValueError("geometry_mode must be 'legacy' or 'direction_distance'")
    return 9 if mode == "legacy" else 3


def direction_distance(offset):
    """offset is already expressed in image-short-side units; zero -> [0,0,0]."""
    distance = offset.norm(dim=-1, keepdim=True)
    direction = offset / distance.clamp(min=1e-6)
    return torch.cat((direction, distance.log1p()), -1)
