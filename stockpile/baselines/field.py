"""Neural field dynamics baseline adapted to the full-scene height task."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


INPUT_CHANNELS = (
    "normalized_terrain",
    "absolute_terrain",
    "trajectory_height",
    "trajectory_support",
    "initial_position_gaussian",
    "sin_heading",
    "cos_heading",
    "sin_arm",
    "cos_arm",
    "sin_bucket",
    "cos_bucket",
)


def field_inputs(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Only pre-action observations, trajectory and initial pose; no targets."""
    x, before, pose = batch["x"], batch["height_before"], batch["dig_pose"]
    height, width = x.shape[-2:]
    yy = torch.arange(height, device=x.device, dtype=x.dtype)[None, :, None]
    xx = torch.arange(width, device=x.device, dtype=x.dtype)[None, None, :]
    distance = (xx - pose[:, 0, None, None]).square() + (yy - pose[:, 1, None, None]).square()
    start = torch.exp(-distance / (2 * 6.0**2))[:, None]
    return torch.cat((x[:, :1], before, x[:, 2:4], start, x[:, 4:]), dim=1)


class ConvPair(nn.Sequential):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1),
            nn.ReLU(),
        )


class ShallowFieldNet(nn.Module):
    """Three downsamplings, local convolutions, no globally coupled norm."""

    def __init__(self, base_channels: int = 4):
        super().__init__()
        c = base_channels
        self.encoders = nn.ModuleList(
            [
                ConvPair(len(INPUT_CHANNELS), c),
                ConvPair(c, 2 * c),
                ConvPair(2 * c, 4 * c),
                ConvPair(4 * c, 8 * c),
            ]
        )
        self.decoders = nn.ModuleList(
            [
                ConvPair(12 * c, 4 * c),
                ConvPair(6 * c, 2 * c),
                ConvPair(3 * c, c),
            ]
        )
        self.output = nn.Conv2d(c, 1, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, encoder in enumerate(self.encoders):
            if i:
                value = F.max_pool2d(value, 2)
            value = encoder(value)
            skips.append(value)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = decoder(torch.cat((skip, value), dim=1))
        return self.output(value)


class FieldPredictor(nn.Module):
    """Single continuous height-change output, with no mask head or hard gate."""

    def __init__(self, base_channels: int = 76):
        super().__init__()
        self.network = ShallowFieldNet(base_channels)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.network(field_inputs(batch))
