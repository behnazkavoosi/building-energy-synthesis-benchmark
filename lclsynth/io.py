"""Load real and synthetic windows, always returned in kWh with shape (N, T, 1).

Scales used by the generators:
- Diffusion-TS and TimeVAE are trained on windows scaled to [-1, 1] with one global
  min-max scaler (fit on the real training windows) and return samples in that scale.
- MC-TimeGAN is trained on kWh windows, scales them internally and returns kWh.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lclsynth.paths import DATASET_DIR, DATASET_KEY

WINDOW_LENGTH = 168
GENERATORS = ("diffusionts", "mctimegan", "timevae")


def load_global_scaler(dataset_dir: Path = DATASET_DIR) -> dict:
    with open(dataset_dir / f"{DATASET_KEY}_scaler.json", encoding="utf-8") as f:
        return json.load(f)["global_scaler"]


def to_unit_range(arr: np.ndarray, stats: dict) -> np.ndarray:
    """kWh -> [-1, 1], clipped (the transform used to prepare the training data)."""
    scaled = (arr - stats["min"]) / stats["range"] * 2.0 - 1.0
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def to_kwh(arr: np.ndarray, stats: dict) -> np.ndarray:
    """[-1, 1] -> kWh."""
    return (((arr + 1.0) / 2.0) * float(stats["range"]) + float(stats["min"])).astype(np.float32)


def _as_windows(arr: np.ndarray, path: Path, horizon: int) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.ndim != 3 or arr.shape[1] != horizon or arr.shape[2] != 1:
        raise ValueError(f"{path}: expected windows of shape (N, {horizon}, 1), got {arr.shape}")
    return arr.astype(np.float32)


def load_real(split: str, dataset_dir: Path = DATASET_DIR, horizon: int = WINDOW_LENGTH) -> np.ndarray:
    """Real train or test windows in kWh."""
    path = dataset_dir / "mctimegan" / f"{DATASET_KEY}_{split}.csv"
    return _as_windows(pd.read_csv(path).to_numpy(), path, horizon)


def load_window_index(split: str, dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """One row per window: household, start/end time, season, ..."""
    return pd.read_csv(dataset_dir / f"{DATASET_KEY}_{split}_window_index.csv")


def load_synthetic(
    generator: str,
    path: Path,
    stats: dict,
    horizon: int = WINDOW_LENGTH,
) -> np.ndarray:
    """Synthetic windows of one generator, converted to kWh."""
    path = Path(path)
    if generator == "diffusionts":
        return to_kwh(_as_windows(np.load(path), path, horizon), stats)
    if generator == "timevae":
        npz = np.load(path)
        arr = npz["data"] if "data" in npz.files else npz[npz.files[0]]
        return to_kwh(_as_windows(arr, path, horizon), stats)
    if generator == "mctimegan":
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in df.columns if str(c).lower().startswith("unnamed")])
        return _as_windows(df.to_numpy(), path, horizon)
    raise ValueError(f"Unknown generator {generator!r}; choose from {GENERATORS}")
