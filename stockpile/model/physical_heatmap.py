"""Geometric sweep, soft contact and material-dependent peripheral disturbance.

The trajectory image retains the last recorded height at each pixel.
The prior approximates the orientation using the initial pose.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .physics_config import validate_profile


class PhysicalSweepPrior(nn.Module):
    def __init__(
        self,
        profile: dict,
        edge_softness_m: float = 0.12,
        contact_softness_m: float = 0.04,
        contact_margin_m: float = 0.0,
        uncontacted_sweep_weight: float = 0.15,
        spread_scale: float = 1.0,
        max_spread_m: float = 1.5,
        spread_weight: float = 0.35,
        gravity_m_s2: float = 9.82,
        fallback_sigma_pixels: float = 6.0,
        source_chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.profile = validate_profile(profile)
        parameters = (
            edge_softness_m,
            contact_softness_m,
            contact_margin_m,
            uncontacted_sweep_weight,
            spread_scale,
            max_spread_m,
            spread_weight,
            gravity_m_s2,
            fallback_sigma_pixels,
        )
        if not all(math.isfinite(float(value)) for value in parameters):
            raise ValueError("Heatmap options must be finite.")
        if (
            min(
                edge_softness_m,
                contact_softness_m,
                max_spread_m,
                gravity_m_s2,
                fallback_sigma_pixels,
            )
            <= 0
        ):
            raise ValueError(
                "Physical lengths, softness, gravity and fallback sigma must be positive."
            )
        if (
            spread_scale < 0
            or not 0 <= uncontacted_sweep_weight <= 1
            or not 0 <= spread_weight <= 1
        ):
            raise ValueError("Invalid spread scale or mixture weights.")
        if source_chunk_size < 1:
            raise ValueError("source_chunk_size must be positive.")
        self.edge_softness_m = float(edge_softness_m)
        self.contact_softness_m = float(contact_softness_m)
        self.contact_margin_m = float(contact_margin_m)
        self.uncontacted_sweep_weight = float(uncontacted_sweep_weight)
        self.spread_scale = float(spread_scale)
        self.max_spread_m = float(max_spread_m)
        self.spread_weight = float(spread_weight)
        self.gravity_m_s2 = float(gravity_m_s2)
        self.fallback_sigma_pixels = float(fallback_sigma_pixels)
        self.source_chunk_size = int(source_chunk_size)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, pose: torch.Tensor, height_before: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = x.shape
        p = self.profile
        if (height, width) != (p["image_height"], p["image_width"]):
            raise ValueError(
                "Input grid differs from the physical profile; silent resizing is not allowed."
            )
        if height_before.shape != (batch, 1, height, width):
            raise ValueError("height_before must have shape [B, 1, H, W] in dataset height units.")
        if (
            not torch.isfinite(height_before).all()
            or not torch.isfinite(x[:, 2:4]).all()
            or not torch.isfinite(pose).all()
        ):
            raise ValueError("Non-finite terrain, trajectory or pose.")
        # Fixed prior construction has no trainable parameters. Disable AMP
        # here; only the learned heatmap correction and U-Net use autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, pose, height_before = x.float(), pose.float(), height_before.float()
            metres_per_unit = p["height_scale"] * (p["height_max_m"] - p["height_min_m"]) / 255.0
            terrain = height_before[:, 0] * metres_per_unit + p["height_min_m"]
            trajectory = x[:, 2] * metres_per_unit + p["height_min_m"]
            dx_m, dy_m = p["terrain_size_x_m"] / (width - 1), p["terrain_size_z_m"] / (height - 1)
            half_width = p["cutting_width_m"] / 2
            # Each tracked point represents the midpoint of the
            # toothed lower edge. Centre the full cutting segment at that point;
            # apply neither an offset correction nor offset uncertainty.
            edge_sigma = self.edge_softness_m
            quantum = (p["height_max_m"] - p["height_min_m"]) / 255.0
            contact_tau = math.hypot(self.contact_softness_m, quantum)
            # Crop conservatively around path points. Beyond three spread
            # radii the omitted Gaussian tail is small; priors never hard-mask outputs.
            margin_m = half_width + 3 * self.max_spread_m + 4 * edge_sigma
            margin_x, margin_y = math.ceil(margin_m / dx_m), math.ceil(margin_m / dy_m)
            names = (
                "sweep_prior",
                "contact_prior",
                "material_prior",
                "base_dig_heatmap",
                "heatmap_support",
            )
            maps = {name: torch.zeros((batch, 1, height, width), device=x.device) for name in names}
            for b in range(batch):
                points = torch.nonzero(x[b, 3] > 0.5, as_tuple=False)
                if not len(points):
                    yy, xx = torch.meshgrid(
                        torch.arange(height, device=x.device),
                        torch.arange(width, device=x.device),
                        indexing="ij",
                    )
                    fallback = torch.exp(
                        -0.5
                        * ((xx - pose[b, 0]).square() + (yy - pose[b, 1]).square())
                        / self.fallback_sigma_pixels**2
                    )
                    maps["base_dig_heatmap"][b, 0] = fallback
                    maps["heatmap_support"][b, 0] = (fallback > 0.01).float()
                    continue
                low = points.amin(dim=0).tolist()
                high = points.amax(dim=0).tolist()
                y0, x0 = max(0, low[0] - margin_y), max(0, low[1] - margin_x)
                y1, x1 = min(height, high[0] + margin_y + 1), min(width, high[1] + margin_x + 1)
                yy, xx = torch.meshgrid(
                    torch.arange(y0, y1, device=x.device, dtype=torch.float32),
                    torch.arange(x0, x1, device=x.device, dtype=torch.float32),
                    indexing="ij",
                )
                query_height = terrain[b, y0:y1, x0:x1]
                shape = query_height.shape
                sweep, contact, peripheral = (torch.zeros(shape, device=x.device) for _ in range(3))
                cosine, sine = torch.cos(pose[b, 2]), torch.sin(pose[b, 2])
                for start in range(0, len(points), self.source_chunk_size):
                    source = points[start : start + self.source_chunk_size]
                    sy, sx = source[:, 0], source[:, 1]
                    delta_x = (xx[None] - sx[:, None, None]) * dx_m
                    delta_y = (yy[None] - sy[:, None, None]) * dy_m
                    forward = delta_x * cosine + delta_y * sine
                    lateral = -delta_x * sine + delta_y * cosine
                    # Distance to a finite transverse cutting segment.
                    distance2 = (
                        forward.square() + (lateral.abs() - half_width).clamp_min(0).square()
                    )
                    geometry = torch.exp(-0.5 * distance2 / edge_sigma**2)
                    tip_height = trajectory[b, sy, sx]
                    gap = query_height[None] - tip_height[:, None, None]
                    soft_contact = torch.sigmoid((gap - self.contact_margin_m) / contact_tau)
                    sweep = torch.maximum(sweep, geometry.amax(dim=0))
                    contact = torch.maximum(contact, (geometry * soft_contact).amax(dim=0))

                    # Mohr-Coulomb-inspired heuristic: compare overburden stress
                    # rho*g*d (Pa) with cohesion (Pa), then set a depth/friction
                    # length scale. This is not an exact soil failure-plane law.
                    depth = (terrain[b, sy, sx] - tip_height - self.contact_margin_m).clamp_min(0)
                    overburden = p["density_kg_m3"] * self.gravity_m_s2 * depth
                    mobility = overburden / (overburden + p["cohesion_pa"] + 1e-6)
                    radius = (
                        self.spread_scale * depth * mobility / math.tan(p["friction_angle_rad"])
                    ).clamp(max=self.max_spread_m)
                    source_contact = torch.sigmoid(
                        (terrain[b, sy, sx] - tip_height - self.contact_margin_m) / contact_tau
                    )
                    spread_kernel = torch.exp(
                        -0.5 * distance2 / (edge_sigma + radius[:, None, None]).square()
                    )
                    influence = spread_kernel * (source_contact * mobility)[:, None, None]
                    peripheral = torch.maximum(peripheral, influence.amax(dim=0))
                # Peripheral disturbance is explicitly outside the sweep union.
                peripheral = peripheral * (1 - sweep)
                cut = (
                    self.uncontacted_sweep_weight * sweep
                    + (1 - self.uncontacted_sweep_weight) * contact
                )
                base = 1 - (1 - cut) * (1 - self.spread_weight * peripheral)
                region = (sweep + peripheral > 0.01).float()
                for name, value in zip(names, (sweep, contact, peripheral, base, region)):
                    maps[name][b, 0, y0:y1, x0:x1] = value.clamp(0, 1)
            return maps


class PhysicalHeatmapGenerator(nn.Module):
    """Keep the original 13-channel correction CNN; replace only its prior."""

    def __init__(
        self,
        profile: dict,
        generator_channels: int = 16,
        residual_scale: float = 1.5,
        **prior_options,
    ) -> None:
        super().__init__()
        if generator_channels <= 0 or not math.isfinite(residual_scale) or residual_scale < 0:
            raise ValueError("Invalid heatmap generator channels or residual scale.")
        self.physical_prior = PhysicalSweepPrior(profile, **prior_options)
        self.residual_scale = float(residual_scale)
        self.generator = nn.Sequential(
            nn.Conv2d(13, generator_channels, 3, padding=1),
            nn.GroupNorm(1, generator_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(generator_channels, generator_channels, 3, padding=1),
            nn.GroupNorm(1, generator_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(generator_channels, 1, 1),
        )
        nn.init.zeros_(self.generator[-1].weight)
        nn.init.zeros_(self.generator[-1].bias)

    def forward(
        self, x: torch.Tensor, pose: torch.Tensor, height_before: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        priors = self.physical_prior(x, pose, height_before)
        base = priors["base_dig_heatmap"]
        height, width = x.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=x.device, dtype=torch.float32),
            torch.arange(width, device=x.device, dtype=torch.float32),
            indexing="ij",
        )
        dx = xx[None, None] - pose[:, 0, None, None, None]
        dy = yy[None, None] - pose[:, 1, None, None, None]
        cosine = torch.cos(pose[:, 2, None, None, None])
        sine = torch.sin(pose[:, 2, None, None, None])
        scale = max(height, width)
        forward = (dx * cosine + dy * sine) / scale
        lateral = (-dx * sine + dy * cosine) / scale
        radial = torch.sqrt(dx.square() + dy.square()) / scale
        features = torch.cat((x[:, :1], base, x[:, 2:], forward, lateral, radial), dim=1)
        residual = self.generator(features)
        priors["dig_heatmap"] = torch.sigmoid(
            torch.logit(base.clamp(1e-4, 1 - 1e-4)) + self.residual_scale * residual.float()
        )
        return priors
