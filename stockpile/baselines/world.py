"""Trajectory-conditioned world model for the local comparison.

The VAE follows the topology of nikitakuchur/landscape-generator (vae/vae.ipynb).
"""

import torch
from torch import nn
from torch.nn import functional as F


class HeightVAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        widths = [1, 32, 64, 128, 256]
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, padding=1) for a, b in zip(widths[:-1], widths[1:])
        )
        self.mu = nn.Linear(4096, latent_dim)
        self.logvar = nn.Linear(4096, latent_dim)
        self.expand = nn.Linear(latent_dim, 4096)
        self.upconvs = nn.ModuleList(
            nn.Conv2d(a, b, 3, padding=1) for a, b in [(256, 128), (128, 64), (64, 32), (32, 1)]
        )

    def encode(self, x):
        for conv in self.convs:
            x = F.leaky_relu(F.max_pool2d(conv(x), 2), negative_slope=0.01)
        x = x.flatten(1)
        return self.mu(x), self.logvar(x)

    def decode(self, z):
        x = F.leaky_relu(self.expand(z), 0.01).reshape(-1, 256, 4, 4)
        for i, conv in enumerate(self.upconvs):
            x = conv(F.interpolate(x, size=8 * 2**i, mode="nearest"))
            x = torch.sigmoid(x) if i == 3 else F.leaky_relu(x, 0.01)
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decode(z), mu, logvar


def vae_loss(reconstruction, target, mu, logvar):
    # Sum spatial and latent terms per sample, then average the batch.
    # Averaging each term over all its elements changes the relative KL weight.
    mse = (reconstruction - target).square().flatten(1).sum(1).mean()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(1).mean()
    return mse + 0.1 * kl


class LatentTransition(nn.Module):
    def __init__(self, condition_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64 + condition_dim + 1, 1024),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),
            nn.Linear(1024, 1024),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),
            nn.Linear(1024, 64),
        )

    def forward(self, z, condition, height_range):
        return self.net(torch.cat([z, condition, height_range], dim=1))


def edge_blend(before, prediction, width=6):
    """Explicit implementation choice: linear distance-to-edge ramp in pixels."""
    if width <= 0:
        return prediction
    h, w = before.shape[-2:]
    y = torch.arange(h, device=before.device)
    x = torch.arange(w, device=before.device)
    distance = torch.minimum(
        torch.minimum(y, h - 1 - y)[:, None], torch.minimum(x, w - 1 - x)[None, :]
    )
    alpha = (distance / width).clamp(0, 1).to(before.dtype)
    return before + alpha * (prediction - before)


class TrajectoryConditioner(nn.Module):
    def __init__(self, condition_dim=64):
        super().__init__()
        if condition_dim not in (4, 64):
            raise ValueError("Comparison conditions are 64D or 4D")
        self.image = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=4, padding=2),
            nn.LeakyReLU(0.01),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(1024 + 8, 128), nn.LeakyReLU(0.01), nn.Linear(128, 64)
        )
        self.bottleneck = nn.Linear(64, 4) if condition_dim == 4 else nn.Identity()

    def forward(self, trajectory, pose):
        return self.bottleneck(self.fusion(torch.cat([self.image(trajectory), pose], 1)))


class ConditionalTransition(nn.Module):
    def __init__(self, condition_dim=64):
        super().__init__()
        self.conditioner = TrajectoryConditioner(condition_dim)
        self.transition = LatentTransition(condition_dim)

    def forward(self, z, trajectory, pose, height_range):
        return self.transition(z, self.conditioner(trajectory, pose), height_range)


def resize(x, size=64):
    return F.interpolate(x, (size, size), mode="bilinear", align_corners=False)


class LocalTransition(nn.Module):
    """A VAE and one transition with either a 4D or 64D condition."""

    def __init__(self, dimension):
        super().__init__()
        self.vae = HeightVAE()
        self.transition = ConditionalTransition(dimension)

    def forward(self, batch):
        h = batch["height_before"]
        z = self.vae.encode(resize(h))[0]
        dh = h.amax((-2, -1)) - h.amin((-2, -1))
        predicted = self.transition(z, batch["trace"], batch["condition_pose"], dh)
        return resize(self.vae.decode(predicted), h.shape[-1])
