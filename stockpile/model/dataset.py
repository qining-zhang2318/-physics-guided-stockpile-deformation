"""Load one simulated excavation per CSV row."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


DEFAULT_CSV = Path("data/dirt/train.csv")
IMAGE_SHAPE = (256, 256)
INPUT_CHANNELS = (
    "terrain",
    "learned_heatmap",
    "trajectory_height",
    "trajectory_support",
    "sin_heading",
    "cos_heading",
    "sin_arm",
    "cos_arm",
    "sin_bucket",
    "cos_bucket",
)


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an unresized 8-bit grayscale PNG, including identical RGB channels."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"Expected a PNG: {path}")
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] in (3, 4):
        if not np.all(array[..., :3] == array[..., :1]):
            raise ValueError(f"RGB channels must contain identical heights: {path}")
        array = array[..., 0]
    if array.shape != IMAGE_SHAPE or array.dtype != np.uint8:
        raise ValueError(
            f"Expected a 256x256 8-bit height map, got {array.shape}/{array.dtype}: {path}"
        )
    return array.astype(np.float32)


def build_inputs(
    before: np.ndarray,
    trajectory: np.ndarray,
    initial_pose: np.ndarray,
    height_scale: float = 255.0,
    normalize_height: bool = True,
) -> dict[str, torch.Tensor]:
    """Shared train/inference preprocessing; arrays contain raw PNG gray values.

    initial_pose is [pixel_x, pixel_y, heading, arm_angle, bucket_angle].
    All angles are radians. Heading 0 points up the image (-row),
    so the image-space yaw is heading - pi/2.
    """
    pose = np.asarray(initial_pose, dtype=np.float32)
    if before.shape != IMAGE_SHAPE or trajectory.shape != IMAGE_SHAPE:
        raise ValueError("Terrain and trajectory must both have shape (256, 256).")
    if pose.shape != (5,) or not np.isfinite(pose).all():
        raise ValueError("initial_pose must contain five finite numbers.")
    if not np.isfinite(height_scale) or height_scale <= 0:
        raise ValueError("height_scale must be finite and positive.")
    h, w = IMAGE_SHAPE
    if not (0 <= pose[0] < w and 0 <= pose[1] < h):
        raise ValueError(f"Initial position outside the 256x256 image: {pose[:2]}")
    if not np.isfinite(before).all() or not np.isfinite(trajectory).all():
        raise ValueError("Input images must contain finite values.")
    terrain = before.astype(np.float32) / height_scale
    if normalize_height:
        terrain = (terrain - terrain.mean()) / max(float(terrain.std()), 1e-6)
    channels = [
        terrain,
        np.zeros(IMAGE_SHAPE, dtype=np.float32),
        trajectory.astype(np.float32) / height_scale,
        (trajectory > 0).astype(np.float32),
    ]
    for angle in pose[2:]:
        channels.extend(
            np.full(IMAGE_SHAPE, value, dtype=np.float32)
            for value in (np.sin(angle), np.cos(angle))
        )
    return {
        "x": torch.from_numpy(np.stack(channels).astype(np.float32)),
        "dig_pose": torch.tensor([pose[0], pose[1], pose[2] - np.pi / 2], dtype=torch.float32),
        "initial_pose": torch.from_numpy(pose.copy()),
        "height_before": torch.from_numpy((before / height_scale)[None].astype(np.float32)),
    }


class DigDataset(Dataset):
    """Inputs: before + trajectory + initial pose; targets: before - after.

    A zero trajectory pixel is treated as unknown/background. The source PNG
    cannot distinguish an unvisited pixel from a visited pixel at height <= 0.
    """

    PATH_COLUMNS = ("before_image", "after_image", "trajectory_image")
    POSE_COLUMNS = (
        "initial_x",
        "initial_y",
        "initial_heading",
        "initial_arm_angle",
        "initial_bucket_angle",
    )

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_CSV,
        root_dir: str | Path | None = None,
        change_threshold: float = 0.02,
        height_scale: float = 255.0,
        normalize_height: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.root_dir = Path(root_dir).expanduser().resolve() if root_dir else self.csv_path.parent
        self.height_scale = float(height_scale)
        self.change_threshold = float(change_threshold)
        self.normalize_height = bool(normalize_height)
        if not np.isfinite(self.height_scale) or self.height_scale <= 0:
            raise ValueError("height_scale must be finite and positive.")
        if not np.isfinite(self.change_threshold) or self.change_threshold < 0:
            raise ValueError("change_threshold must be finite and non-negative.")
        self.samples = pd.read_csv(self.csv_path, encoding="utf-8-sig")
        columns = (*self.PATH_COLUMNS, *self.POSE_COLUMNS)
        if set(self.samples.columns) != set(columns):
            raise ValueError(f"Expected the CSV columns: {', '.join(columns)}")
        if self.samples.empty or self.samples.isna().any().any():
            raise ValueError("CSV must contain samples without missing values.")
        poses = self.samples[list(self.POSE_COLUMNS)].to_numpy(dtype=np.float32)
        if not np.isfinite(poses).all():
            raise ValueError("CSV pose columns must be finite numbers.")
        if ((poses[:, :2] < 0) | (poses[:, :2] >= 256)).any():
            raise ValueError("CSV initial positions must be inside the 256x256 image.")
        # Resolve once and fail before a long training run if an image is missing.
        for column in self.PATH_COLUMNS:
            paths = [self.resolve_image(value) for value in self.samples[column]]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {column}: {path}")
            self.samples[column] = paths

    def resolve_image(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root_dir / path

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.samples.iloc[index]
        before = load_grayscale(row["before_image"])
        after = load_grayscale(row["after_image"])
        trajectory = load_grayscale(row["trajectory_image"])
        sample = build_inputs(
            before,
            trajectory,
            row[list(self.POSE_COLUMNS)].to_numpy(dtype=np.float32),
            self.height_scale,
            self.normalize_height,
        )
        delta = (before - after) / self.height_scale
        mask = np.abs(delta) > self.change_threshold
        sample.update(
            mask=torch.from_numpy(mask[None].astype(np.float32)),
            delta_h=torch.from_numpy(delta[None].astype(np.float32)),
            height_after=torch.from_numpy((after / self.height_scale)[None].astype(np.float32)),
            sample_index=torch.tensor(index, dtype=torch.long),
        )
        return sample
