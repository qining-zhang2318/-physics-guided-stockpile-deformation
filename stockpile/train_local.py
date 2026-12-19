"""Local-window preparation and two-phase training for the trajectory baseline."""

import copy
import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .baselines.world import HeightVAE, LocalTransition, resize, vae_loss
from .experiment import GEOMETRY, to_device
from .local import local_observations, select_edge


def local_data(dataset, ids, device):
    rows = []
    for batch in DataLoader(Subset(dataset, ids), batch_size=16):
        rows.append(local_observations(batch, GEOMETRY))
    return to_device({key: torch.cat([r[key] for r in rows]) for key in rows[0]}, device)


def take(data, ids):
    return {key: value[ids] for key, value in data.items()}


def vae_images(data):
    return torch.cat([resize(data[k]) for k in ("height_before", "height_after")])


def step(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def fit_vae(train, valid, device, epochs):
    model = HeightVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    images, val_images = vae_images(train), vae_images(valid)
    best = anchor = math.inf
    progress = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(images)).split(32):
            x = images[ids]
            y, mean, logvar = model(x)
            step(optimizer, vae_loss(y, x, mean, logvar))
        model.eval()
        total = 0.0
        with torch.no_grad():
            for x in val_images.split(32):
                y, mean, logvar = model(x)
                total += len(x) * vae_loss(y, x, mean, logvar).item()
        score = total / len(val_images)
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite VAE validation loss")
        if score < best:
            best = score
            state = copy.deepcopy(model.state_dict())
        if score < anchor * 0.995:
            anchor, progress = score, epoch
        if epoch == 1 or epoch % 50 == 0:
            print(f"VAE epoch {epoch}, validation loss {score:.6f}", flush=True)
        if epoch >= 300 and epoch - progress >= 100:
            break
    return state


@torch.no_grad()
def encode(vae, images):
    return torch.cat([vae.encode(resize(batch))[0] for batch in images.split(32)])


def fit_transition(run, train, valid, device, epochs, vae_epochs, save):
    state = fit_vae(train, valid, device, vae_epochs)
    torch.manual_seed(run.seed + 1000)
    model = LocalTransition(int(run.variant[len("trajectory") :])).to(device)
    model.vae.load_state_dict(state)
    model.vae.eval().requires_grad_(False)
    network = model.transition
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0001)
    before = train["height_before"]
    z = encode(model.vae, before)
    target = encode(model.vae, train["height_after"])
    dh = before.amax((-2, -1)) - before.amin((-2, -1))
    best = anchor = math.inf
    progress = 0
    for epoch in range(1, epochs + 1):
        network.train()
        for ids in torch.randperm(len(z)).split(32):
            predicted = network(z[ids], train["trace"][ids], train["condition_pose"][ids], dh[ids])
            step(optimizer, F.mse_loss(predicted, target[ids]))
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                raw = torch.cat(
                    [model(take(valid, ids)) for ids in torch.arange(len(valid["x"])).split(32)]
                )
                score, width = select_edge(raw, valid)
            print(f"Transition epoch {epoch}, validation MRE {score:.5f}%", flush=True)
            if score < best:
                best = score
                save(model, epoch, edge_width=width)
            if score < anchor * 0.995:
                anchor, progress = score, epoch
        if epoch >= 150 and epoch - progress >= 100:
            break
