"""Model registry, released checkpoints and the shared simulation protocol."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from .ablations import coupling, prior, regression
from .baselines.field import FieldPredictor
from .baselines.world import LocalTransition
from .local import local_observations, local_profile
from .model.dataset import DigDataset
from .model.two_stage_model import TwoStageModel

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
GEOMETRY = CONFIG["geometry"]
MAIN = ("full", "nfd", "local", "trajectory4", "trajectory64")
ABLATIONS = {
    key.split("_")[0]: key for family in (prior, coupling, regression) for key in family.VARIANTS
}
ABLATIONS.update(C0="C0_full_fp32", C3="C3_aux_mask_fp32")
FROZEN = ("frozen_dirt", "frozen_target")
TRANSFER = ("full_ft", "scratch")
LOCAL = MAIN[2:]
GROUPS = ("main", "ablations", "sand", "iron")
SIZES = (5, 10, 20, 40, 56)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_profile(data, material):
    return read_json(data / material / "physics.json")


@dataclass(frozen=True)
class Run:
    variant: str = "full"
    material: str = "dirt"
    seed: int = 42
    k: int = 0

    def __post_init__(self):
        if self.variant not in (*MAIN, *ABLATIONS, *FROZEN, *TRANSFER):
            raise ValueError("Unknown variant")
        if self.material not in ("dirt", "sand", "iron"):
            raise ValueError("Unknown material")
        if (self.material != "dirt") != (self.variant in (*TRANSFER, *FROZEN)):
            raise ValueError("Use full_ft, scratch, frozen_dirt or frozen_target on sand or iron.")
        if self.variant in TRANSFER:
            if self.k not in SIZES:
                raise ValueError(f"Choose --k from {SIZES} for target training.")
        elif self.k:
            raise ValueError("Use --k only with full_ft or scratch.")
        if self.variant in FROZEN and self.seed != 42:
            raise ValueError("Frozen evaluations use the seed-42 dirt model.")
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative.")

    @property
    def group(self):
        if self.variant in ABLATIONS:
            return "ablations"
        return self.material if self.material != "dirt" else "main"

    @property
    def fp32(self):
        return self.variant in ("C0", "C3", "N0", "N1")

    @property
    def local(self):
        return self.variant in LOCAL

    def checkpoint(self, weights):
        base = weights / self.group / self.variant
        if self.k:
            base = base / f"k{self.k}"
        return base / f"seed{self.seed}.safetensors"

    def build(self, data):
        name = self.variant
        if name == "nfd":
            return FieldPredictor()
        if name.startswith("trajectory"):
            return LocalTransition(int(name[len("trajectory") :]))
        profile = read_profile(data, "dirt" if name == "frozen_dirt" else self.material)
        if self.local:
            profile = local_profile(profile, GEOMETRY)
        config = dict(CONFIG["model"], heatmap_physics=profile)
        if name not in ABLATIONS:
            return TwoStageModel(**config)
        if name in ("C0", "C3"):
            name = {"C0": "S0", "C3": "S3"}[name]
        factory = {
            "A": prior.AblationModel,
            "S": coupling.StructureModel,
            "N": regression.NoMaskModel,
        }[name[0]]
        return factory(ABLATIONS[name], **config)

    def restore(self, model, weights, trained=None):
        source = Run() if self.variant in FROZEN else self
        if trained:
            record = read_json(trained / "run.json")
            path = trained / "model.safetensors"
        else:
            records = read_json(weights / source.group / "index.json")
            record = next((x for x in records if matches(x, source)), None)
            path = source.checkpoint(weights)
        if record is None or not matches(record, source):
            raise ValueError(f"No matching run for {source}. Check the seed, variant and material.")
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        return record


def matches(record, run):
    return all(record.get(k) == v for k, v in asdict(run).items())


def group_runs(weights, group):
    for name in GROUPS if group == "all" else (group,):
        for item in read_json(weights / name / "index.json"):
            run = Run(**{key: item[key] for key in ("variant", "material", "seed", "k")})
            if run.group != name:
                raise ValueError(f"Wrong index for {run}")
            yield run
        if name in ("sand", "iron"):
            for variant in FROZEN:
                yield Run(variant, name)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--variant", choices=(*MAIN, *ABLATIONS, *TRANSFER, *FROZEN), default="full")
    p.add_argument("--material", choices=("dirt", "sand", "iron"), default="dirt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def split_indices(dataset, run):
    split = read_json(dataset.csv_path.parent / "split.json")
    train, val = split["train_indices"], split["val_indices"]
    if sorted(train + val) != list(range(len(dataset))):
        raise ValueError("The split must partition every development row exactly once.")
    return (train[: run.k] if run.k else train), val


def dataset_for(run, data, train=False):
    name = "train.csv" if train else "test.csv"
    return DigDataset(data / run.material / name)


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def test_batches(run, data, batch_size):
    for batch in DataLoader(dataset_for(run, data), batch_size=batch_size, shuffle=False):
        yield local_observations(batch, GEOMETRY) if run.local else batch


def forward(model, variant, batch):
    if variant == "nfd":
        return {"delta_h_pred": model(batch)}
    if variant.startswith("trajectory"):
        return {"delta_h_pred": batch["height_before"] - model(batch)}
    return model(batch["x"], batch["dig_pose"], batch["height_before"])
