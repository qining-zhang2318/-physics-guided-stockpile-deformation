"""Stage 1: predict the spatial excavation mask."""

from __future__ import annotations

import torch
from torch import nn

from .unet import Up


class MaskDecoder(nn.Module):
    """Decode shared encoder features and expose task-specific feature maps."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")

        c = base_channels
        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)
        self.output_conv = nn.Conv2d(c, 1, kernel_size=1)

    def forward(
        self, encoder_features: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if len(encoder_features) != 5:
            raise ValueError("MaskDecoder expects five encoder feature maps.")

        x1, x2, x3, x4, x5 = encoder_features
        mask4 = self.up1(x5, x4)
        mask3 = self.up2(mask4, x3)
        mask2 = self.up3(mask3, x2)
        mask1 = self.up4(mask2, x1)
        logits = self.output_conv(mask1)

        # Full-to-low resolution order aligns each feature with x1 through x4.
        return logits, (mask1, mask2, mask3, mask4)
