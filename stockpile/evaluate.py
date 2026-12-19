"""Evaluate one checkpoint or a complete group on the held-out passes."""

import json
from dataclasses import asdict
from pathlib import Path

import torch

from .baselines.world import edge_blend
from .experiment import (
    CONFIG,
    GROUPS,
    Run,
    forward,
    group_runs,
    parser,
    read_profile,
    test_batches,
    to_device,
)
from .model.physical_heatmap import PhysicalSweepPrior


def scores(predicted, observed, error, valid, sweep=None):
    """Overlap averages over passes. Height metrics pool observed changed cells."""
    observed = observed & valid
    predicted = predicted & valid
    count = lambda x: x.flatten(1).sum(1).double()
    tp = count(predicted & observed)
    fp = count(predicted & ~observed)
    fn = count(~predicted & observed)
    union = tp + fp + fn
    if not torch.isfinite(error[valid]).all() or not observed.any():
        raise ValueError("Need finite predictions and a nonempty observed change region.")
    active = error[observed]
    result = {
        "passes": len(tp),
        "changed_cells": active.numel(),
        "dice": torch.where(union == 0, 1.0, 2 * tp / (tp + union)).mean().item(),
        "iou": torch.where(union == 0, 1.0, tp / union).mean().item(),
        "foreground_mae_m": active.abs().mean().item(),
        "foreground_rmse_m": active.square().mean().sqrt().item(),
        "background_mae_m": error[valid & ~observed].abs().mean().item(),
        "all_rmse_m": error[valid].square().mean().sqrt().item(),
        "global_precision": (tp.sum() / (tp + fp).sum().clamp_min(1)).item(),
        "global_recall": (tp.sum() / (tp + fn).sum().clamp_min(1)).item(),
        "mean_fp": fp.mean().item(),
        "mean_fn": fn.mean().item(),
    }
    if sweep is not None:
        for name, region in (("inside", sweep), ("outside", ~sweep)):
            cell_errors = error[observed & region]
            result[name + "_cells"] = cell_errors.numel()
            result[name + "_mae_m"] = (
                cell_errors.abs().mean().item() if cell_errors.numel() else None
            )
    return result


@torch.inference_mode()
def evaluate(run, model, record, batches, scale, device, sweep=None):
    model.eval()
    rows = []
    for data in batches:
        batch = to_device(data, device)
        before = batch["height_before"]
        if run.local:
            if run.variant.startswith("trajectory"):
                raw = model(batch)
            else:
                raw = before - forward(model, run.variant, batch)["delta_h_pred"].float()
            after = edge_blend(before, raw, record["edge_width"])
            predicted = (before - after).abs() > 0.02
            error = after.double() - batch["height_after"].double()
        else:
            output = forward(model, run.variant, batch)
            delta = output["delta_h_pred"].float()
            if run.fp32 or run.variant == "nfd":
                predicted = delta.abs() > record.get("delta_threshold", 0.02)
            else:
                predicted = output["mask_pred"] >= 0.5
            error = delta.double() - batch["delta_h"].double()
        observed = batch["mask"].bool()
        valid = batch["valid"] if run.local else torch.ones_like(observed)
        rows.append(tuple(v.cpu() for v in (predicted, observed, error * scale, valid)))
    return scores(*(torch.cat(parts) for parts in zip(*rows)), sweep=sweep)


@torch.inference_mode()
def bucket_sweep(batches, physics, device):
    # The analysis uses identical geometry for every intervention, including A0.
    prior = PhysicalSweepPrior(physics, **CONFIG["model"]["heatmap_prior"]).to(device)
    masks = []
    for data in batches:
        x, pose, h = (data[key].to(device) for key in ("x", "dig_pose", "height_before"))
        masks.append((prior(x, pose, h)["sweep_prior"] >= 0.5).cpu())
    return torch.cat(masks)


def evaluate_runs(runs, data, weights, device, batch_size=None, trained=None):
    previous = None
    for run in runs:
        # Match the batch shapes and convolution algorithms of the local comparison.
        default_size = 32 if run.variant.startswith("trajectory") else (8 if run.local else 4)
        size = batch_size or default_size
        key = run.material, run.local, size
        if key != previous:
            batches = list(test_batches(run, data, size))
            physics = read_profile(data, run.material)
            scale = physics["height_max_m"] - physics["height_min_m"]
            sweep = None
            if not run.local and run.material == "dirt":
                sweep = bucket_sweep(batches, physics, device)
            previous = key
        model = run.build(data)
        record = run.restore(model, weights, trained)
        if run.local:
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True, allow_tf32=True
            ):
                result = evaluate(run, model.to(device), record, batches, scale, device, sweep)
        else:
            result = evaluate(run, model.to(device), record, batches, scale, device, sweep)
        yield {**asdict(run), "epoch": record["epoch"], **result}
        del model


def main():
    p = parser(__doc__)
    select = p.add_mutually_exclusive_group()
    select.add_argument(
        "--group", choices=(*GROUPS, "all"), help="Evaluate a complete weight archive."
    )
    select.add_argument("--trained", type=Path, help="Run directory produced by stockpile.train.")
    p.add_argument(
        "--batch-size", type=int, help="Override the experiment-specific evaluation size."
    )
    p.add_argument("--output", type=Path, help="New JSON file for the per-run metrics.")
    args = p.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        p.error("Batch size must be positive.")
    if args.output and args.output.exists():
        p.error("Choose a new output file.")
    if args.group:
        runs = sorted(group_runs(args.weights, args.group), key=lambda r: (r.material, r.local))
    else:
        runs = [Run(args.variant, args.material, args.seed, args.k)]
    records = []
    for row in evaluate_runs(
        runs, args.data, args.weights, torch.device(args.device), args.batch_size, args.trained
    ):
        print(json.dumps(row, allow_nan=False), flush=True)
        records.append(row)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(records, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
