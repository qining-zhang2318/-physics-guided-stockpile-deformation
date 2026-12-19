"""Factorial intervention on mask-context fusion and final output gating."""

import torch
from .prior import AblationModel

VARIANTS = {
    "S0_full": "Full model (fusion + gate)",
    "S1_no_fusion": "No multiscale mask context; gate retained",
    "S2_no_gate": "Mask context retained; no output gate",
    "S3_no_fusion_no_gate": "Neither mask context nor output gate",
}


def zero_context(module, inputs, output):
    # Zero AFTER normalization/affine projection: zeroing projection inputs
    # alone would still permit its affine parameters to inject a context.
    return torch.zeros_like(output)


class StructureModel(AblationModel):
    def __init__(self, variant, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # Construct the exact A6 module tree and RNG sequence, then intervene.
        # The parent's self.variant must remain A6_full for its prior logic.
        super().__init__("A6_full", **kwargs)
        self.structure_variant = variant
        self.fusion_enabled = variant in ("S0_full", "S2_no_gate")
        self.gate_enabled = variant in ("S0_full", "S1_no_fusion")
        if not self.fusion_enabled:
            for projection in self.height_decoder.mask_projections:
                projection.requires_grad_(False)
                projection.register_forward_hook(zero_context)

    def forward(self, x, dig_pose, height_before):
        result = super().forward(x, dig_pose, height_before)
        if not self.gate_enabled:
            result["delta_h_pred"] = result["delta_h_raw"]
        return result
