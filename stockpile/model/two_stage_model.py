"""Original shared U-Net and decoders, conditioned by a physical heatmap."""

from __future__ import annotations

import torch
from torch import nn

from .physical_heatmap import PhysicalHeatmapGenerator
from .stage1_mask_net import MaskDecoder
from .stage2_height_net import HeightDecoder
from .unet import UNetEncoder


class TwoStageModel(nn.Module):
    def __init__(
        self,
        heatmap_physics: dict,
        in_channels: int = 10,
        base_channels: int = 32,
        heatmap_generator_channels: int = 16,
        heatmap_residual_scale: float = 1.5,
        heatmap_prior: dict | None = None,
    ) -> None:
        super().__init__()
        if in_channels != 10:
            raise ValueError("The dataset requires exactly 10 input channels.")
        self.heatmap = PhysicalHeatmapGenerator(
            heatmap_physics,
            heatmap_generator_channels,
            heatmap_residual_scale,
            **(heatmap_prior or {}),
        )
        self.encoder = UNetEncoder(in_channels, base_channels)
        self.mask_decoder = MaskDecoder(base_channels)
        self.height_decoder = HeightDecoder(base_channels)

    def forward(
        self, x: torch.Tensor, dig_pose: torch.Tensor, height_before: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 10:
            raise ValueError("Expected x with shape [B, 10, H, W].")
        if dig_pose.shape != (x.shape[0], 3):
            raise ValueError("Expected dig_pose [B, 3]: x, y, image-space yaw.")
        priors = self.heatmap(x, dig_pose, height_before)
        conditioned = torch.cat((x[:, :1], priors["dig_heatmap"], x[:, 2:]), dim=1)
        encoder_features = self.encoder(conditioned)
        mask_logits, mask_features = self.mask_decoder(encoder_features)
        mask_pred = torch.sigmoid(mask_logits)
        delta_h_raw = self.height_decoder(encoder_features, mask_features, mask_pred)
        return {
            **priors,
            "x_conditioned": conditioned,
            "mask_logits": mask_logits,
            "mask_pred": mask_pred,
            "delta_h_raw": delta_h_raw,
            "delta_h_pred": mask_pred * delta_h_raw,
        }
