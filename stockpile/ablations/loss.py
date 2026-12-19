"""Explicit balanced regression plus unchanged physical heatmap regularizers."""

import torch
from torch import nn
from torch.nn import functional as F


class RegressionLoss(nn.Module):
    def __init__(self, config, regularize=True):
        super().__init__()
        self.config = dict(config)
        self.regularize = regularize
        self.height_weight_scale = 1.0

    def set_height_weight_scale(self, scale):
        self.height_weight_scale = float(scale)

    def forward(self, outputs, batch):
        pred = outputs["delta_h_pred"].float()
        mask = (batch["mask"] >= 0.5).float()
        target = torch.where(mask.bool(), batch["delta_h"].float(), torch.zeros_like(pred))
        error = F.smooth_l1_loss(pred, target, beta=self.config["huber_beta"], reduction="none")
        foreground = (error * mask).sum() / mask.sum().clamp_min(1e-6)
        background = (error * (1 - mask)).sum() / (1 - mask).sum().clamp_min(1e-6)
        foreground_weight = self.config["raw_height_weight"] + self.config["final_height_weight"]
        background_weight = self.config["final_height_weight"] * self.config["background_weight"]
        task = foreground_weight * foreground + background_weight * background
        zero = pred.new_zeros(())
        prior_loss, smooth, area, center = zero, zero, zero, zero
        if self.regularize:
            h = outputs["dig_heatmap"].float()
            base = outputs["base_dig_heatmap"].float()
            prior_loss = F.mse_loss(h, base)
            smooth = (h[:, :, :, 1:] - h[:, :, :, :-1]).abs().mean() + (
                h[:, :, 1:, :] - h[:, :, :-1, :]
            ).abs().mean()
            area = (h * (1 - outputs["heatmap_support"].float())).mean()
            height, width = h.shape[-2:]
            yy, xx = torch.meshgrid(
                torch.arange(height, device=h.device, dtype=h.dtype),
                torch.arange(width, device=h.device, dtype=h.dtype),
                indexing="ij",
            )
            mass, base_mass = h.sum((2, 3)).clamp_min(1e-6), base.sum((2, 3)).clamp_min(1e-6)
            hx, hy = (h * xx).sum((2, 3)) / mass, (h * yy).sum((2, 3)) / mass
            bx, by = (base * xx).sum((2, 3)) / base_mass, (base * yy).sum((2, 3)) / base_mass
            center = (
                ((hx - bx) / max(height, width)).square()
                + ((hy - by) / max(height, width)).square()
            ).mean()
        total = self.height_weight_scale * task
        for name, value in [
            ("prior", prior_loss),
            ("smooth", smooth),
            ("area", area),
            ("center", center),
        ]:
            total = total + self.config[f"heatmap_{name}_weight"] * value
        return dict(
            loss=total,
            height_task_loss=task,
            foreground=foreground,
            background=background,
            heatmap_prior=prior_loss,
            heatmap_smooth=smooth,
            heatmap_area=area,
            heatmap_center=center,
        )
