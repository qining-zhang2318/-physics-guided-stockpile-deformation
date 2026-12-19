"""Stage 2: regress raw height change conditioned on the predicted mask."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .unet import Up


class MaskContextProjection(nn.Sequential):
    """Compress a mask-decoder feature and its probability map for fusion."""

    def __init__(self, mask_channels: int, out_channels: int) -> None:
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        super().__init__(
            nn.Conv2d(mask_channels + 1, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )


class HeightDecoder(nn.Module):
    """Decode height change with mask semantics fused at every output scale."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")

        c = base_channels
        context_channels = (
            max(8, c // 4),
            max(8, c // 2),
            max(8, c),
            max(8, c * 2),
        )
        mask_channels = (c, c * 2, c * 4, c * 8)
        self.mask_projections = nn.ModuleList(
            MaskContextProjection(mask_ch, context_ch)
            for mask_ch, context_ch in zip(mask_channels, context_channels)
        )

        self.up1 = Up(c * 16, c * 8 + context_channels[3], c * 8)
        self.up2 = Up(c * 8, c * 4 + context_channels[2], c * 4)
        self.up3 = Up(c * 4, c * 2 + context_channels[1], c * 2)
        self.up4 = Up(c * 2, c + context_channels[0], c)
        self.output_conv = nn.Conv2d(c, 1, kernel_size=1)

    @staticmethod
    def _resize_mask(mask: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        if mask.shape[-2:] == feature.shape[-2:]:
            return mask
        return F.interpolate(mask, size=feature.shape[-2:], mode="bilinear", align_corners=False)

    def forward(
        self,
        encoder_features: tuple[torch.Tensor, ...],
        mask_features: tuple[torch.Tensor, ...],
        mask_pred: torch.Tensor,
    ) -> torch.Tensor:
        if len(encoder_features) != 5:
            raise ValueError("HeightDecoder expects five encoder feature maps.")
        if len(mask_features) != 4:
            raise ValueError("HeightDecoder expects four mask-decoder feature maps.")
        if mask_pred.ndim != 4 or mask_pred.shape[1] != 1:
            raise ValueError("mask_pred must have shape [B, 1, H, W].")

        x1, x2, x3, x4, x5 = encoder_features
        encoder_skips = (x1, x2, x3, x4)
        contexts = []
        for projection, mask_feature, encoder_skip in zip(
            self.mask_projections, mask_features, encoder_skips
        ):
            if mask_feature.shape[-2:] != encoder_skip.shape[-2:]:
                raise ValueError("Mask and encoder features must align at every scale.")
            probability = self._resize_mask(mask_pred, mask_feature)
            contexts.append(projection(torch.cat((mask_feature, probability), dim=1)))

        context1, context2, context3, context4 = contexts
        height4 = self.up1(x5, torch.cat((x4, context4), dim=1))
        height3 = self.up2(height4, torch.cat((x3, context3), dim=1))
        height2 = self.up3(height3, torch.cat((x2, context2), dim=1))
        height1 = self.up4(height2, torch.cat((x1, context1), dim=1))
        return self.output_conv(height1)
