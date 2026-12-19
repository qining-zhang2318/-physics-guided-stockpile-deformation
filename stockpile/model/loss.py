"""Loss functions for the two-stage excavation model.

Stage 1 learns where excavation occurs (weighted BCE + Dice).  Stage 2
learns the height change inside the ground-truth excavation region.  A final
loss also checks the soft-mask-gated height map and suppresses changes in the
background.
"""

from __future__ import annotations

from typing import Dict, Mapping

import torch
from torch import nn
from torch.nn import functional as F


def _masked_mean(
    value: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return the mean over selected pixels, or zero for an empty region."""
    return (value * mask).sum() / mask.sum().clamp_min(eps)


class TwoStageLoss(nn.Module):
    """Combined segmentation and height-regression loss.

    Expected model outputs are the dictionary returned by ``TwoStageModel``.
    Targets use the new dataset names ``mask`` and ``delta_h``.

    Args:
        pos_weight: Extra BCE weight for excavation pixels.  A useful value is
            ``number_of_background_pixels / number_of_foreground_pixels``,
            usually clipped to the range [1, 20].
        mask_bce_weight: Weight of the pixel-wise mask classification loss.
        mask_dice_weight: Weight of the mask overlap loss.
        raw_height_weight: Weight of height regression inside the true mask.
        final_height_weight: Weight of the gated final-output loss.
        background_weight: Relative penalty for non-zero final output outside
            the true mask.
        heatmap_prior_weight: Weight for keeping the latent heatmap near the
            ellipse prior.
        heatmap_smooth_weight: Weight for spatial smoothness of the latent
            heatmap.
        heatmap_area_weight: Weight for discouraging over-large heatmap
            activation.
        heatmap_center_weight: Weight for keeping the heatmap center near the
            annotated dig point.
        huber_beta: Transition point of Smooth L1 (Huber) loss.  This should be
            expressed in the same units as ``delta_h``.
        eps: Numerical-stability constant.
    """

    def __init__(
        self,
        pos_weight: float = 1.0,
        mask_bce_weight: float = 1.0,
        mask_dice_weight: float = 1.0,
        raw_height_weight: float = 2.0,
        final_height_weight: float = 1.0,
        background_weight: float = 0.1,
        heatmap_prior_weight: float = 0.01,
        heatmap_smooth_weight: float = 0.001,
        heatmap_area_weight: float = 0.001,
        heatmap_center_weight: float = 0.001,
        huber_beta: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if pos_weight <= 0:
            raise ValueError("pos_weight must be positive.")
        if huber_beta <= 0:
            raise ValueError("huber_beta must be positive.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        weights = (
            mask_bce_weight,
            mask_dice_weight,
            raw_height_weight,
            final_height_weight,
            background_weight,
            heatmap_prior_weight,
            heatmap_smooth_weight,
            heatmap_area_weight,
            heatmap_center_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("Loss weights must be non-negative.")

        self.register_buffer("pos_weight", torch.tensor(float(pos_weight), dtype=torch.float32))
        self.mask_bce_weight = float(mask_bce_weight)
        self.mask_dice_weight = float(mask_dice_weight)
        self.raw_height_weight = float(raw_height_weight)
        self.final_height_weight = float(final_height_weight)
        self.background_weight = float(background_weight)
        self.heatmap_prior_weight = float(heatmap_prior_weight)
        self.heatmap_smooth_weight = float(heatmap_smooth_weight)
        self.heatmap_area_weight = float(heatmap_area_weight)
        self.heatmap_center_weight = float(heatmap_center_weight)
        self.huber_beta = float(huber_beta)
        self.eps = float(eps)
        self.height_weight_scale = 1.0

    def set_height_weight_scale(self, scale: float) -> None:
        """Scale both height objectives, primarily for training warm-up."""
        if not 0.0 <= scale <= 1.0:
            raise ValueError("Height weight scale must be between 0 and 1.")
        self.height_weight_scale = float(scale)

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        required = {
            "mask_logits",
            "mask_pred",
            "delta_h_raw",
            "delta_h_pred",
        }
        missing = required.difference(outputs)
        if missing:
            raise KeyError(f"Model outputs are missing: {sorted(missing)}")

        # Keep spatial reductions in float32: 256x256 sums can overflow float16.
        logits = outputs["mask_logits"].float()
        mask_pred = outputs["mask_pred"].float()
        delta_h_raw = outputs["delta_h_raw"].float()
        delta_h_pred = outputs["delta_h_pred"].float()

        mask_source = batch["mask"]
        delta_source = batch["delta_h"]
        mask_gt = (mask_source >= 0.5).to(device=logits.device, dtype=logits.dtype)
        delta_source = delta_source.to(device=logits.device, dtype=logits.dtype)

        tensors = (mask_pred, delta_h_raw, delta_h_pred, mask_gt, delta_source)
        if any(tensor.shape != logits.shape for tensor in tensors):
            shapes = [tuple(logits.shape), *(tuple(t.shape) for t in tensors)]
            raise ValueError(
                "All predictions and targets must have the same shape; got " f"{shapes}."
            )

        # torch.where is intentional: NaN * 0 would still be NaN outside the
        # valid excavation region.
        delta_gt = torch.where(mask_gt.bool(), delta_source, torch.zeros_like(delta_source))

        # Stage 1: pixel correctness plus whole-region overlap.
        mask_bce = F.binary_cross_entropy_with_logits(
            logits,
            mask_gt,
            pos_weight=self.pos_weight.to(dtype=logits.dtype),
        )
        reduce_dims = tuple(range(1, mask_pred.ndim))
        intersection = (mask_pred * mask_gt).sum(dim=reduce_dims)
        denominator = mask_pred.sum(dim=reduce_dims) + mask_gt.sum(dim=reduce_dims)
        mask_dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()

        # Stage 2: make the raw height branch learn depth even when the
        # predicted soft mask is still inaccurate early in training.
        raw_error = F.smooth_l1_loss(
            delta_h_raw,
            delta_gt,
            reduction="none",
            beta=self.huber_beta,
        )
        raw_height = _masked_mean(raw_error, mask_gt, self.eps)

        # Joint result: accurate inside the excavation and near zero outside.
        final_error = F.smooth_l1_loss(
            delta_h_pred,
            delta_gt,
            reduction="none",
            beta=self.huber_beta,
        )
        final_foreground = _masked_mean(final_error, mask_gt, self.eps)
        final_background = _masked_mean(final_error, 1.0 - mask_gt, self.eps)
        final_height = final_foreground + self.background_weight * final_background
        heatmap_prior = logits.new_zeros(())
        heatmap_smooth = logits.new_zeros(())
        heatmap_area = logits.new_zeros(())
        heatmap_center = logits.new_zeros(())

        if "dig_heatmap" in outputs:
            dig_heatmap = outputs["dig_heatmap"].to(device=logits.device, dtype=logits.dtype)
            if dig_heatmap.shape != logits.shape:
                raise ValueError(
                    "dig_heatmap must have the same shape as mask logits; got "
                    f"{tuple(dig_heatmap.shape)} and {tuple(logits.shape)}."
                )
            # Preserve known tool width; suppress activation outside the
            # physically plausible sweep/periphery rather than shrinking all area.
            if "heatmap_support" in outputs:
                heatmap_area = (dig_heatmap * (1 - outputs["heatmap_support"].float())).mean()
            else:
                heatmap_area = dig_heatmap.mean()
            heatmap_smooth = (dig_heatmap[:, :, :, 1:] - dig_heatmap[:, :, :, :-1]).abs().mean() + (
                dig_heatmap[:, :, 1:, :] - dig_heatmap[:, :, :-1, :]
            ).abs().mean()

            if "base_dig_heatmap" in outputs:
                base_dig_heatmap = outputs["base_dig_heatmap"].to(
                    device=logits.device, dtype=logits.dtype
                )
                if base_dig_heatmap.shape != dig_heatmap.shape:
                    raise ValueError(
                        "base_dig_heatmap must match dig_heatmap shape; got "
                        f"{tuple(base_dig_heatmap.shape)} and {tuple(dig_heatmap.shape)}."
                    )
                heatmap_prior = F.mse_loss(dig_heatmap, base_dig_heatmap)

            if "dig_pose" in batch:
                dig_pose = batch["dig_pose"].to(device=logits.device, dtype=logits.dtype)
                if dig_pose.ndim != 2 or dig_pose.shape[1] < 2:
                    raise ValueError("dig_pose must have shape [B, 3] or [B, 2].")
                height, width = dig_heatmap.shape[-2:]
                y_coords = torch.arange(height, device=logits.device, dtype=logits.dtype)
                x_coords = torch.arange(width, device=logits.device, dtype=logits.dtype)
                yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
                mass = dig_heatmap.sum(dim=(2, 3)).clamp_min(self.eps)
                center_x = (dig_heatmap * xx.view(1, 1, height, width)).sum(dim=(2, 3)) / mass
                center_y = (dig_heatmap * yy.view(1, 1, height, width)).sum(dim=(2, 3)) / mass
                normalizer = torch.as_tensor(
                    max(height, width), device=logits.device, dtype=logits.dtype
                )
                target_x = dig_pose[:, 0].view(-1, 1)
                target_y = dig_pose[:, 1].view(-1, 1)
                if "base_dig_heatmap" in outputs and "sweep_prior" in outputs:
                    # A full path need not be centred at the initial point.
                    prior = outputs["base_dig_heatmap"].float()
                    prior_mass = prior.sum(dim=(2, 3)).clamp_min(self.eps)
                    target_x = (prior * xx.view(1, 1, height, width)).sum(dim=(2, 3)) / prior_mass
                    target_y = (prior * yy.view(1, 1, height, width)).sum(dim=(2, 3)) / prior_mass
                heatmap_center = (
                    ((center_x - target_x) / normalizer).square()
                    + ((center_y - target_y) / normalizer).square()
                ).mean()

        total = (
            self.mask_bce_weight * mask_bce
            + self.mask_dice_weight * mask_dice
            + self.height_weight_scale * self.raw_height_weight * raw_height
            + self.height_weight_scale * self.final_height_weight * final_height
            + self.heatmap_prior_weight * heatmap_prior
            + self.heatmap_smooth_weight * heatmap_smooth
            + self.heatmap_area_weight * heatmap_area
            + self.heatmap_center_weight * heatmap_center
        )

        return {
            "loss": total,
            "mask_bce": mask_bce,
            "mask_dice": mask_dice,
            "raw_height": raw_height,
            "final_height": final_height,
            "final_foreground": final_foreground,
            "final_background": final_background,
            "heatmap_prior": heatmap_prior,
            "heatmap_smooth": heatmap_smooth,
            "heatmap_area": heatmap_area,
            "heatmap_center": heatmap_center,
        }
