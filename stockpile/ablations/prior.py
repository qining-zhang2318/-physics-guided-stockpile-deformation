"""Ablations with unchanged shared encoder and decoders."""

from __future__ import annotations

import torch
from ..model.two_stage_model import TwoStageModel

VARIANTS = {
    "A0_no_heatmap": "No heatmap",
    "A1_learned_only": "Learned heatmap only",
    "A2_geometry": "Geometry + residual",
    "A3_geometry_contact": "Geometry + contact + residual",
    "A4_geometry_material": "Geometry + material + residual",
    "A5_fixed_physics": "Fixed full physical prior",
    "A6_full": "Full method",
}


def loss_config(config, variant):
    result = dict(config)
    if variant in ("A0_no_heatmap", "A1_learned_only"):
        for key in ("heatmap_prior_weight", "heatmap_area_weight", "heatmap_center_weight"):
            result[key] = 0.0
    if variant == "A0_no_heatmap":
        result["heatmap_smooth_weight"] = 0.0
    return result


def task_loss_config(config):
    result = dict(config)
    for key in result:
        if key.startswith("heatmap_") and key.endswith("_weight"):
            result[key] = 0.0
    return result


class AblationModel(TwoStageModel):
    def __init__(self, variant, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # Always initialize every original module, in the same order. Public
        # weights match for a common seed before variant-specific freezing.
        super().__init__(**kwargs)
        self.variant = variant
        if variant in ("A0_no_heatmap", "A5_fixed_physics"):
            self.heatmap.generator.requires_grad_(False)

    def prior_maps(self, x, pose, height_before):
        if self.variant in ("A0_no_heatmap", "A1_learned_only"):
            zero = torch.zeros_like(height_before, dtype=torch.float32)
            return {
                k: zero
                for k in (
                    "sweep_prior",
                    "contact_prior",
                    "material_prior",
                    "base_dig_heatmap",
                    "heatmap_support",
                )
            }
        maps = self.heatmap.physical_prior(x, pose, height_before)
        if self.variant in ("A5_fixed_physics", "A6_full"):
            return dict(maps)
        g, c, m = (maps[k] for k in ("sweep_prior", "contact_prior", "material_prior"))
        if self.variant in ("A2_geometry", "A3_geometry_contact"):
            m = torch.zeros_like(m)
        if self.variant in ("A2_geometry", "A4_geometry_material"):
            c = torch.zeros_like(c)
            cut = g
        else:
            a = self.heatmap.physical_prior.uncontacted_sweep_weight
            cut = a * g + (1 - a) * c
        b = self.heatmap.physical_prior.spread_weight
        base = 1 - (1 - cut) * (1 - b * m)
        support = (g + m > 0.01).float()
        # Preserve the original initial-point Gaussian fallback on empty paths.
        empty = (x[:, 3:4] > 0.5).flatten(1).sum(1) == 0
        base = torch.where(empty[:, None, None, None], maps["base_dig_heatmap"], base)
        support = torch.where(empty[:, None, None, None], maps["heatmap_support"], support)
        return dict(
            sweep_prior=g,
            contact_prior=c,
            material_prior=m,
            base_dig_heatmap=base,
            heatmap_support=support,
        )

    def forward(self, x, dig_pose, height_before):
        priors = self.prior_maps(x, dig_pose, height_before)
        base = priors["base_dig_heatmap"]
        if self.variant == "A0_no_heatmap":
            heatmap = torch.zeros_like(base)
        elif self.variant == "A5_fixed_physics":
            heatmap = torch.sigmoid(torch.logit(base.clamp(1e-4, 1 - 1e-4)))
        else:
            if self.variant == "A1_learned_only":
                base = torch.full_like(base, 0.5)
                priors["base_dig_heatmap"] = base
            height, width = x.shape[-2:]
            yy, xx = torch.meshgrid(
                torch.arange(height, device=x.device, dtype=torch.float32),
                torch.arange(width, device=x.device, dtype=torch.float32),
                indexing="ij",
            )
            dx = xx[None, None] - dig_pose[:, 0, None, None, None]
            dy = yy[None, None] - dig_pose[:, 1, None, None, None]
            cosine = torch.cos(dig_pose[:, 2, None, None, None])
            sine = torch.sin(dig_pose[:, 2, None, None, None])
            scale = max(height, width)
            forward = (dx * cosine + dy * sine) / scale
            lateral = (-dx * sine + dy * cosine) / scale
            radial = torch.sqrt(dx.square() + dy.square()) / scale
            features = torch.cat((x[:, :1], base, x[:, 2:], forward, lateral, radial), dim=1)
            residual = self.heatmap.generator(features)
            heatmap = torch.sigmoid(
                torch.logit(base.clamp(1e-4, 1 - 1e-4))
                + self.heatmap.residual_scale * residual.float()
            )
        conditioned = torch.cat((x[:, :1], heatmap, x[:, 2:]), dim=1)
        features = self.encoder(conditioned)
        logits, mask_features = self.mask_decoder(features)
        probability = torch.sigmoid(logits)
        raw = self.height_decoder(features, mask_features, probability)
        return {
            **priors,
            "dig_heatmap": heatmap,
            "x_conditioned": conditioned,
            "mask_logits": logits,
            "mask_pred": probability,
            "delta_h_raw": raw,
            "delta_h_pred": probability * raw,
        }
