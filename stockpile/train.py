"""Train one model with the fixed development split and a new output directory."""

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Subset

from .ablations.loss import RegressionLoss
from .ablations.prior import loss_config, task_loss_config
from .experiment import (
    ABLATIONS,
    CONFIG,
    FROZEN,
    TRANSFER,
    Run,
    dataset_for,
    forward,
    parser,
    read_profile,
    split_indices,
    to_device,
)
from .local import select_edge
from .model.loss import TwoStageLoss
from .train_local import fit_transition, local_data, take


def seed_run(run):
    random.seed(run.seed)
    np.random.seed(run.seed)
    torch.manual_seed(run.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = run.variant not in ("full", "nfd")


def criteria(run, device):
    config = CONFIG["loss"]
    if run.variant == "nfd":
        return None, None
    if run.variant in ("N0", "N1"):
        train = RegressionLoss(config)
    else:
        name = ABLATIONS.get(run.variant, run.variant)
        train = TwoStageLoss(**loss_config(config, name))
    if run.fp32:
        valid = RegressionLoss(config, regularize=False)
    elif run.variant in ABLATIONS:
        valid = TwoStageLoss(**task_loss_config(config))
    else:
        valid = TwoStageLoss(**config)
    return train.to(device), valid.to(device)


def objective(output, batch, criterion):
    if criterion is None:
        return (output["delta_h_pred"].float() - batch["delta_h"].float()).square().mean()
    return criterion(output, batch)["loss"]


@torch.no_grad()
def validate(run, model, loader, criterion, device, amp, scale):
    model.eval()
    if run.local:
        raw = []
        for ids in torch.arange(len(loader["x"])).split(8):
            batch = take(loader, ids)
            result = forward(model, run.variant, batch)
            raw.append(batch["height_before"] - result["delta_h_pred"].float())
        score, width = select_edge(torch.cat(raw), loader)
        return score, {"edge_width": width}
    total = count = 0
    target_run = run.variant in TRANSFER
    for data in loader:
        batch = to_device(data, device)
        with torch.autocast(device.type, enabled=amp and not target_run):
            output = forward(model, run.variant, batch)
            if target_run:
                fg = batch["mask"].bool()
                error = (output["delta_h_pred"].float() - batch["delta_h"])[fg]
                total += error.double().square().sum().item()
                count += error.numel()
            else:
                size = len(batch["x"])
                total += objective(output, batch, criterion).item() * size
                count += size
    if count == 0:
        raise ValueError("Empty validation region")
    return (math.sqrt(total / count) * scale if target_run else total / count), {}


@torch.no_grad()
def threshold_by_dice(model, loader, device):
    """Calibrate the field model's change mask using validation passes only."""
    thresholds = (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1)
    scores = dict.fromkeys(thresholds, 0.0)
    model.eval()
    for data in loader:
        batch = to_device(data, device)
        observed = batch["mask"].bool()
        delta = model(batch).abs()
        for t in thresholds:
            predicted = delta > t
            count = lambda m: m.flatten(1).sum(1)
            n = count(observed) + count(predicted)
            dice = torch.where(n > 0, 2 * count(observed & predicted) / n.clamp_min(1), 1.0)
            scores[t] += dice.double().sum().item()
    return max(scores, key=scores.get)


def epoch_batches(run, dataset, training, generator, device):
    if run.local:
        for ids in torch.randperm(len(training["x"])).split(4):
            yield take(training, ids)
        return
    if run.variant in ("full", "nfd"):
        loader = training
    else:
        order = torch.randperm(len(training), generator=generator).tolist()
        loader = DataLoader(Subset(dataset, [training[i] for i in order]), batch_size=4)
    for batch in loader:
        yield to_device(batch, device)


def train(args):
    run = Run(args.variant, args.material, args.seed, args.k)
    if run.variant in FROZEN:
        raise ValueError("Use stockpile.evaluate for frozen models.")
    device = torch.device(args.device)
    transition = run.variant.startswith("trajectory")
    epochs = args.epochs or (600 if transition else 50)
    vae_epochs = args.vae_epochs
    dataset = dataset_for(run, args.data, train=True)
    train_ids, val_ids = split_indices(dataset, run)
    if args.smoke_test:
        epochs = vae_epochs = 1
        train_ids, val_ids = train_ids[:4], val_ids[:4]
    if run.local:
        training = local_data(dataset, train_ids, device)
        validation = local_data(dataset, val_ids, device)
    else:
        training = train_ids
        validation = DataLoader(Subset(dataset, val_ids), batch_size=4)
    profile = read_profile(args.data, run.material)
    scale = profile["height_max_m"] - profile["height_min_m"]
    seed_run(run)
    generator = torch.Generator().manual_seed(
        run.seed + (100000 if run.variant in ABLATIONS else 0)
    )
    if run.variant == "full":
        # Preserve the original split draw before the first training shuffle.
        torch.randperm(len(dataset), generator=generator)
    if run.variant in ("full", "nfd"):
        training = DataLoader(
            Subset(dataset, train_ids), batch_size=4, shuffle=True, generator=generator
        )

    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "model.safetensors"

    def save(model, epoch, **details):
        state = {
            key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()
        }
        save_file(state, str(path))
        meta = dict(asdict(run), epoch=epoch, smoke_test=args.smoke_test, **details)
        (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if transition:
        fit_transition(run, training, validation, device, epochs, vae_epochs, save)
        return

    model = run.build(args.data)
    if run.variant == "full_ft":
        Run().restore(model, args.weights)
    model.to(device)
    loss_fn, val_loss = criteria(run, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    lr = 0.0001 if run.variant == "full_ft" else 0.001
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    amp = device.type == "cuda" and not run.fp32
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=1024.0)
    best = math.inf
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        if loss_fn is not None:
            warmup = 1.0 if run.variant == "full_ft" else min(1.0, epoch / 10)
            loss_fn.set_height_weight_scale(warmup)
        total = count = 0
        for batch in epoch_batches(run, dataset, training, generator, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                output = forward(model, run.variant, batch)
                loss = objective(output, batch, loss_fn)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(norm) and scaler.get_scale() <= 1.0:
                raise FloatingPointError("Nonfinite gradients")
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item() * len(batch["x"])
            count += len(batch["x"])
        scheduler.step()
        value, details = validate(run, model, validation, val_loss, device, amp, scale)
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite validation score")
        print(
            f"Epoch {epoch}/{epochs}, train {total/count:.6f}, validation {value:.6f}", flush=True
        )
        # The matched FP32 panel uses the same final epoch for every architecture.
        if epoch == epochs if run.fp32 else value < best:
            save(model, epoch, **details)
            best, best_epoch = value, epoch
        if run.variant in TRANSFER and epoch >= 20 and epoch - best_epoch >= 10:
            break
    if run.variant == "nfd":
        model.load_state_dict(load_file(str(path)), strict=True)
        save(model, best_epoch, delta_threshold=threshold_by_dice(model, validation, device))


def main():
    p = parser(__doc__)
    p.add_argument(
        "--output", type=Path, required=True, help="New directory for model and metadata."
    )
    p.add_argument("--epochs", type=int, help="Override the default training horizon.")
    p.add_argument("--vae-epochs", type=int, default=1000)
    p.add_argument(
        "--smoke-test", action="store_true", help="One small training and validation batch."
    )
    args = p.parse_args()
    if (args.epochs is not None and args.epochs < 1) or args.vae_epochs < 1:
        p.error("Epoch counts must be positive.")
    if args.output.exists():
        p.error("The output directory already exists. Choose a new one.")
    train(args)


if __name__ == "__main__":
    main()
