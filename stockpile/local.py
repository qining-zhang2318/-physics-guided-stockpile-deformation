"""Common forward-aligned local observations and validation scores."""

import math
import torch
from torch.nn import functional as F
from .baselines.world import edge_blend


def local_grid(pose, geometry, h=256, w=256):
    """Rows increase along digging direction; columns increase to its right.

    Cell centres: forward [-0.95,4.15]m and lateral [-2.55,2.55]m.
    Pixel coordinates are normalised with align_corners=True.
    """
    n = geometry["roi_size"]
    step = geometry["roi_side_m"] / n
    forward = (torch.arange(n, dtype=pose.dtype, device=pose.device) + 0.5) * step - geometry[
        "approach_offset_m"
    ]
    lateral = (torch.arange(n, dtype=pose.dtype, device=pose.device) + 0.5) * step - geometry[
        "roi_side_m"
    ] / 2
    s, l = torch.meshgrid(forward, lateral, indexing="ij")
    sn, cs = pose[:, 2].sin()[:, None, None], pose[:, 2].cos()[:, None, None]
    x = pose[:, 0, None, None] + (s * sn + l * cs) / geometry["spacing_x"]
    y = pose[:, 1, None, None] + (-s * cs + l * sn) / geometry["spacing_y"]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1), valid[:, None]


def crop(images, pose, geometry):
    grid, valid = local_grid(pose, geometry, *images.shape[-2:])
    # Border extension is defined, but invalid cells are excluded from metrics.
    return (
        F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=True),
        valid,
    )


def local_observations(bundle, geometry):
    before, origin = bundle["height_before"], bundle["initial_pose"]
    terrain, valid = crop(before, origin, geometry)
    after, _ = crop(bundle["height_after"], origin, geometry)
    reference = initial_reference(before, origin, geometry)
    n = geometry["roi_size"]
    grid, _ = local_grid(origin, geometry)
    trajectory = bundle["x"][:, 2:3]
    support = (trajectory > 0).float()
    # Interpolate sampled heights only over observed trace pixels. Black
    # background must not artificially lower the bucket's height.
    numerator = F.grid_sample(
        trajectory, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    weight = F.grid_sample(support, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    local_support = (
        F.grid_sample(support, grid, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5
    ).float() * valid
    local_trajectory = numerator / weight.clamp_min(1e-8) * local_support
    pose = origin.clone()
    pose[:, 0] = n / 2 - 0.5
    pose[:, 1] = geometry["approach_offset_m"] / (geometry["roi_side_m"] / n) - 0.5
    # Local rows increase FORWARD; the original model's image-yaw convention
    # is heading-pi/2, hence heading=pi gives forward along positive rows.
    pose[:, 2] = math.pi
    position = pose[:, :2] / (n - 1)
    condition_pose = torch.cat([position, pose[:, 2:].sin(), pose[:, 2:].cos()], 1)
    centered = (terrain - terrain.mean((-2, -1), keepdim=True)) / terrain.std(
        (-2, -1), keepdim=True, correction=0
    ).clamp_min(1e-6)
    channels = [centered, torch.zeros_like(terrain), local_trajectory, local_support]
    for angle in pose[:, 2:].unbind(1):
        channels.extend(
            [
                angle.sin()[:, None, None, None].expand_as(terrain),
                angle.cos()[:, None, None, None].expand_as(terrain),
            ]
        )
    dig_pose = pose[:, :3].clone()
    dig_pose[:, 2] -= math.pi / 2
    delta = terrain - after
    return {
        "valid": valid,
        "reference": reference,
        "trace": torch.cat([local_trajectory, local_support], 1),
        "local_pose": pose,
        "condition_pose": condition_pose,
        "x": torch.cat(channels, 1),
        "dig_pose": dig_pose,
        "height_before": terrain,
        "height_after": after,
        "delta_h": delta,
        "mask": (delta.abs() > 0.02).float(),
    }


def local_profile(profile, geometry):
    result = dict(profile)
    n = geometry["roi_size"]
    # These arrays sample CELL CENTRES spaced 0.1m; their endpoint span is 5.1 m.
    result.update(
        image_width=n,
        image_height=n,
        terrain_size_x_m=(n - 1) * geometry["roi_side_m"] / n,
        terrain_size_z_m=(n - 1) * geometry["roi_side_m"] / n,
    )
    return result


def initial_reference(before, pose, geometry):
    """Eq.(6), sampled once from INITIAL surface at x - delta*e_forward."""
    h, w = before.shape[-2:]
    offset = geometry["approach_offset_m"]
    x = pose[:, 0] - offset * pose[:, 2].sin() / geometry["spacing_x"]
    y = pose[:, 1] + offset * pose[:, 2].cos() / geometry["spacing_y"]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not valid.all():
        raise ValueError("Reference ground point falls outside the observed map")
    grid = torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1)[:, None, None, :]
    return F.grid_sample(before, grid, mode="bilinear", padding_mode="border", align_corners=True)


def select_edge(raw, batch):
    """Choose the blending width by mean relative volume error on validation."""
    valid = batch["valid"]
    after = batch["height_after"].double()
    # Cell area and the common vertical scale cancel in the ratio.
    volume = ((after - batch["reference"]).abs() * valid).flatten(1).sum(1)
    if (volume <= 0).any():
        raise ValueError("Relative error requires positive volumes.")
    scores = {}
    for width in (0, 3, 6):
        h = edge_blend(batch["height_before"], raw, width)
        errors = ((h - after).abs() * valid).flatten(1).sum(1)
        scores[width] = (100 * errors / volume).mean().item()
    best = min(scores, key=scores.get)
    return scores[best], best
