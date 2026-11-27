"""Step 2: cut the hourly series into one-week windows and split them into train/test.

Per household:
- non-overlapping 168-hour windows,
- a window is dropped if more than 5% of its hours were missing or if it is nearly flat
  (std < 0.05 kWh, range < 0.15 kWh or mean absolute step < 0.02 kWh),
- windows are split 80/20 into train/test by week blocks, separately within each season
  (by the season of the window's middle hour),
- households with too few windows are skipped.

A single min-max scaler to [-1, 1] is fit on all training windows. Outputs, under
data/prepared/london_smart_meters/:
    london_smart_meters_scaler.json           scaler and filter settings, per-household stats
    london_smart_meters_meta.csv              user_<i> -> original LCLid
    london_smart_meters_{train,test}_window_index.csv   one row per window (household, times, season)
    mctimegan/   {train,test}.csv (kWh, one row per window) and constant labels
    diffusionts/ {train,test}.npy (scaled to [-1, 1], shape (N, 168, 1))
    timevae/     {train,test}.npz (scaled to [-1, 1], key "data")

Usage (from the repository root):
    python -m scripts.prepare_windows
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lclsynth.io import to_unit_range
from lclsynth.paths import DATASET_KEY, HOURLY_CSV, PREPARED_DIR


@dataclass
class Settings:
    window_length: int = 168          # one week of hourly values
    stride: int = 168                 # non-overlapping
    max_missing_frac: float = 0.05
    min_window_std: float = 0.05      # kWh
    min_window_range: float = 0.15    # kWh
    min_window_mean_abs_diff: float = 0.02  # kWh
    train_frac: float = 0.8
    seed: int = 42
    min_windows_per_season_split: int = 1
    min_train_windows: int = 20
    min_test_windows: int = 5
    min_survival_ratio: float = 0.2   # kept windows / candidate windows


def month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def read_hourly(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long CSV -> wide frame (time x household), households renamed user_1..user_n."""
    raw = pd.read_csv(path, low_memory=False)
    raw = raw.rename(columns={"tstp": "timestamp", "energy(kWh/hh)": "energy"})
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    raw["energy"] = pd.to_numeric(raw["energy"], errors="coerce")
    raw = raw.dropna(subset=["household", "timestamp"])
    raw = raw.groupby(["timestamp", "household"], as_index=False)["energy"].mean()

    wide = raw.pivot(index="timestamp", columns="household", values="energy").sort_index()
    wide.columns.name = None

    rename = {old: f"user_{i + 1}" for i, old in enumerate(wide.columns)}
    meta = pd.DataFrame({"household": list(rename.values()), "original_household_id": list(rename.keys())})
    return meta, wide.rename(columns=rename)


def candidate_windows(series: pd.Series, missing: np.ndarray, household: str, s: Settings) -> tuple[list[dict], int]:
    """Windows that pass the missing-data and flatness filters."""
    values = series.to_numpy(dtype=np.float32)
    n_candidates = max(0, (len(values) - s.window_length) // s.stride + 1)
    records = []

    for start in range(0, len(values) - s.window_length + 1, s.stride):
        end = start + s.window_length
        missing_frac = float(missing[start:end].mean())
        if missing_frac > s.max_missing_frac:
            continue

        w = values[start:end]
        w_std = float(w.std())
        w_range = float(w.max() - w.min())
        w_mad = float(np.mean(np.abs(np.diff(w))))
        if w_std < s.min_window_std or w_range < s.min_window_range or w_mad < s.min_window_mean_abs_diff:
            continue

        mid_time = series.index[start + s.window_length // 2]
        records.append({
            "household": household,
            "start_idx": start,
            "end_idx": end - 1,
            "start_time": series.index[start],
            "end_time": series.index[end - 1],
            "mid_time": mid_time,
            "season": month_to_season(mid_time.month),
            "block_id": start // s.window_length,
            "missing_frac": missing_frac,
            "raw_window_std": w_std,
            "raw_window_range": w_range,
            "raw_window_mean_abs_diff": w_mad,
        })
    return records, n_candidates


def split_by_season_and_block(records: list[dict], s: Settings) -> tuple[list[dict], list[dict]]:
    """Within each season, shuffle week blocks and give the first train_frac of them to train."""
    rng = np.random.default_rng(s.seed)
    train, test = [], []

    for season in sorted({r["season"] for r in records}):
        season_records = [r for r in records if r["season"] == season]
        blocks = sorted({int(r["block_id"]) for r in season_records})
        rng.shuffle(blocks)

        n_blocks = len(blocks)
        split_idx = int(np.floor(s.train_frac * n_blocks))
        split_idx = min(max(split_idx, 1), n_blocks - 1) if n_blocks >= 2 else 1
        train_blocks = set(blocks[:split_idx])

        season_train = [{**r, "split": "train"} for r in season_records if r["block_id"] in train_blocks]
        season_test = [{**r, "split": "test"} for r in season_records if r["block_id"] not in train_blocks]

        # A season only counts if both sides get windows
        if len(season_train) < s.min_windows_per_season_split or len(season_test) < s.min_windows_per_season_split:
            continue
        train.extend(season_train)
        test.extend(season_test)

    return train, test


def process_household(series: pd.Series, household: str, s: Settings):
    """Kept train/test windows (kWh, shape (T, 1) each) and their index records.

    Raises ValueError when the household is skipped.
    """
    series = series.sort_index()
    missing = series.isna().to_numpy()
    filled = series.interpolate(method="time", limit_direction="both").ffill().bfill()

    records, n_candidates = candidate_windows(filled, missing, household, s)
    if not records:
        raise ValueError(f"{household}: no valid windows kept.")
    survival = len(records) / n_candidates if n_candidates else 0.0
    if survival < s.min_survival_ratio:
        raise ValueError(f"{household}: survival ratio {survival:.3f} < {s.min_survival_ratio:.3f}.")

    train_rec, test_rec = split_by_season_and_block(records, s)
    if len(train_rec) < s.min_train_windows:
        raise ValueError(f"{household}: only {len(train_rec)} training windows (min {s.min_train_windows}).")
    if len(test_rec) < s.min_test_windows:
        raise ValueError(f"{household}: only {len(test_rec)} test windows (min {s.min_test_windows}).")

    values = filled.to_numpy(dtype=np.float32)

    def cut(recs):
        return [values[r["start_idx"]:r["start_idx"] + s.window_length].reshape(-1, 1) for r in recs]

    train_w, test_w = cut(train_rec), cut(test_rec)
    stats = {
        "n_candidates": n_candidates,
        "n_kept": len(records),
        "total_survival_ratio": survival,
        "n_train_kept": len(train_rec),
        "n_test_kept": len(test_rec),
        "raw_train_min": float(np.min(train_w)),
        "raw_train_max": float(np.max(train_w)),
        "raw_test_min": float(np.min(test_w)),
        "raw_test_max": float(np.max(test_w)),
    }
    return train_w, test_w, train_rec, test_rec, stats


def save_outputs(out_dir: Path, train_raw: np.ndarray, test_raw: np.ndarray, stats: dict) -> None:
    train_scaled = to_unit_range(train_raw, stats)
    test_scaled = to_unit_range(test_raw, stats)

    # MC-TimeGAN: kWh, one row per window, plus one constant label per window
    d = out_dir / "mctimegan"
    d.mkdir(parents=True, exist_ok=True)
    for split, arr in (("train", train_raw), ("test", test_raw)):
        pd.DataFrame(arr[..., 0]).to_csv(d / f"{DATASET_KEY}_{split}.csv", index=False)
        pd.DataFrame({"label": np.zeros(len(arr), dtype=np.int64)}).to_csv(
            d / f"{DATASET_KEY}_{split}_labels.csv", index=False)

    # Diffusion-TS and TimeVAE: scaled to [-1, 1]
    d = out_dir / "diffusionts"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{DATASET_KEY}_train.npy", train_scaled)
    np.save(d / f"{DATASET_KEY}_test.npy", test_scaled)

    d = out_dir / "timevae"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{DATASET_KEY}_train.npz", data=train_scaled)
    np.savez_compressed(d / f"{DATASET_KEY}_test.npz", data=test_scaled)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hourly-csv", type=Path, default=HOURLY_CSV, help="Output of make_hourly_lcl")
    parser.add_argument("--out-dir", type=Path, default=PREPARED_DIR)
    args = parser.parse_args()
    s = Settings()

    meta, wide = read_hourly(args.hourly_csv)
    print(f"Households: {wide.shape[1]}, hours: {wide.shape[0]} ({wide.index.min()} to {wide.index.max()})")

    train_w, test_w, train_rec, test_rec = [], [], [], []
    household_stats, skipped = {}, []
    for household in wide.columns:
        try:
            tw, sw, tr, sr, st = process_household(wide[household], household, s)
        except ValueError as e:
            print(f"Skipping {e}")
            skipped.append({"household": household, "reason": str(e)})
            continue
        train_w += tw
        test_w += sw
        train_rec += tr
        test_rec += sr
        household_stats[household] = st

    train_raw = np.stack(train_w).astype(np.float32)
    test_raw = np.stack(test_w).astype(np.float32)

    # Global scaler, fit on the training windows only
    lo, hi = float(train_raw.min()), float(train_raw.max())
    global_stats = {"min": lo, "max": hi, "range": (hi - lo) or 1.0,
                    "n_train_values_for_scaler": int(train_raw.size)}

    out_dir = args.out_dir / DATASET_KEY
    out_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out_dir / f"{DATASET_KEY}_meta.csv", index=False)
    pd.DataFrame(train_rec).to_csv(out_dir / f"{DATASET_KEY}_train_window_index.csv", index=False)
    pd.DataFrame(test_rec).to_csv(out_dir / f"{DATASET_KEY}_test_window_index.csv", index=False)
    with open(out_dir / f"{DATASET_KEY}_scaler.json", "w", encoding="utf-8") as f:
        json.dump({
            "scaler_type": "global_train_only_minmax_to_minus_one_to_one",
            "split_type": "season_aware_block_split",
            "settings": asdict(s),
            "global_scaler": global_stats,
            "households": household_stats,
            "skipped_households": skipped,
        }, f, indent=2)
    save_outputs(out_dir, train_raw, test_raw, global_stats)

    train_seasons = pd.DataFrame(train_rec)["season"].value_counts().to_dict()
    test_seasons = pd.DataFrame(test_rec)["season"].value_counts().to_dict()
    print(f"Train windows: {len(train_raw)} {train_seasons}")
    print(f"Test windows:  {len(test_raw)} {test_seasons}")
    print(f"Households kept: {len(household_stats)}, skipped: {len(skipped)}")
    print(f"Scaler (kWh): min {lo:.4f}, max {hi:.4f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
