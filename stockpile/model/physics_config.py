"""Whitelist the physical quantities actually used by the heatmap prior."""

from __future__ import annotations

import math


PROFILE_KEYS = {
    "terrain_size_x_m",
    "terrain_size_z_m",
    "image_width",
    "image_height",
    "height_min_m",
    "height_max_m",
    "cutting_width_m",
    "friction_angle_rad",
    "cohesion_pa",
    "density_kg_m3",
    "height_scale",
}


def validate_profile(profile: dict) -> dict:
    if set(profile) != PROFILE_KEYS:
        raise ValueError(f"Physical profile must contain exactly {sorted(PROFILE_KEYS)}")
    result = {key: float(value) for key, value in profile.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Physical parameters must be finite numbers.")
    for key in (
        "terrain_size_x_m",
        "terrain_size_z_m",
        "cutting_width_m",
        "density_kg_m3",
        "height_scale",
    ):
        if result[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    for key in ("cohesion_pa",):
        if result[key] < 0:
            raise ValueError(f"{key} must be non-negative.")
    for key in ("image_width", "image_height"):
        if result[key] < 16 or int(result[key]) != result[key]:
            raise ValueError(f"{key} must be an integer >= 16.")
        result[key] = int(result[key])
    if result["height_max_m"] <= result["height_min_m"]:
        raise ValueError("height_max_m must exceed height_min_m.")
    if not 0 < result["friction_angle_rad"] < math.pi / 2:
        raise ValueError("friction_angle_rad must be between zero and pi/2.")
    return result
