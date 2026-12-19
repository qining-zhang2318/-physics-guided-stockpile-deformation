"""Reusable U-Net backbone for dense prediction tasks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    """Two 3x3 convolutions, each followed by normalization and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        # GroupNorm is stable even when height-map training uses a small batch.
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1

        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    """Downsample by two, then extract features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.MaxPool2d(kernel_size=2, stride=2), DoubleConv(in_channels, out_channels)
        )


class Up(nn.Module):
    """Upsample and fuse the corresponding encoder skip feature."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # This also makes the network usable for sizes that are not multiples of 16.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class UNetEncoder(nn.Module):
    """Shared U-Net encoder returning skip features from every scale."""

    def __init__(self, in_channels: int, base_channels: int = 32) -> None:
        super().__init__()
        if in_channels <= 0 or base_channels <= 0:
            raise ValueError("Channel counts must be positive integers.")

        c = base_channels
        self.channels = (c, c * 2, c * 4, c * 8, c * 16)
        self.input_conv = DoubleConv(in_channels, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 16)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if x.ndim != 4:
            raise ValueError(f"UNetEncoder expects a [B, C, H, W] tensor, got {tuple(x.shape)}")

        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5
