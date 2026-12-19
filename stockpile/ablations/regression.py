"""Single-task signed height regression."""

import torch
from torch import nn

from .prior import AblationModel
from ..model.unet import Up

VARIANTS = {
    "N0_matched_no_mask": "Remove mask branch; preserve S3 height path",
    "N1_single_unet": "Standard single U-Net, direct signed height change",
}


class PlainDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)
        self.output_conv = nn.Conv2d(c, 1, 1)

    def forward(self, features):
        x1, x2, x3, x4, x5 = features
        h4 = self.up1(x5, x4)
        h3 = self.up2(h4, x3)
        h2 = self.up3(h3, x2)
        return self.output_conv(self.up4(h2, x1))


class NoMaskModel(AblationModel):
    def __init__(self, variant, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # First construct the original seeded module tree. Retained encoder,
        # heatmap and N0 height-path weights therefore match S3 at initialization.
        super().__init__("A6_full", **kwargs)
        self.no_mask_variant = variant
        c = kwargs.get("base_channels", 32)
        del self.mask_decoder
        if variant == "N0_matched_no_mask":
            del self.height_decoder.mask_projections
            self.context_widths = (max(8, c // 4), max(8, c // 2), max(8, c), max(8, c * 2))
        else:
            self.height_decoder = PlainDecoder(c)

    def forward(self, x, dig_pose, height_before):
        priors = self.heatmap(x, dig_pose, height_before)
        conditioned = torch.cat((x[:, :1], priors["dig_heatmap"], x[:, 2:]), dim=1)
        features = self.encoder(conditioned)
        if self.no_mask_variant == "N1_single_unet":
            delta = self.height_decoder(features)
        else:
            x1, x2, x3, x4, x5 = features
            skips = (x1, x2, x3, x4)
            contexts = [
                torch.zeros((f.shape[0], n, *f.shape[-2:]), device=f.device, dtype=f.dtype)
                for f, n in zip(skips, self.context_widths)
            ]
            h4 = self.height_decoder.up1(x5, torch.cat((x4, contexts[3]), dim=1))
            h3 = self.height_decoder.up2(h4, torch.cat((x3, contexts[2]), dim=1))
            h2 = self.height_decoder.up3(h3, torch.cat((x2, contexts[1]), dim=1))
            delta = self.height_decoder.output_conv(
                self.height_decoder.up4(h2, torch.cat((x1, contexts[0]), dim=1))
            )
        return {**priors, "x_conditioned": conditioned, "delta_h_raw": delta, "delta_h_pred": delta}
