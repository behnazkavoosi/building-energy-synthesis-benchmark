"""Step 1: build the hourly London smart meter file used in the paper.

From the Kaggle "Smart meters in London" download:
- reads half-hourly blocks 0 and 1,
- picks 50 households at random from each block (seed 1337),
- fills missing readings by linear interpolation,
- drops households in ACORN-U (unknown socio-economic group),
- sums each pair of half-hours into hourly kWh.

Output: one long CSV with columns household, tstp, energy(kWh/hh).
The energy column keeps the original Kaggle name but holds kWh per HOUR.

Usage (from the repository root):
    python -m scripts.make_hourly_lcl --raw-dir data/raw/smart-meters-in-london
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lclsynth.paths import HOURLY_CSV, RAW_DIR

ENERGY = "energy(kWh/hh)"


def process_block(block_path: Path, households_info: pd.DataFrame, n_households: int, seed: int) -> pd.DataFrame:
    print(f"Processing {block_path.name} ...")
    df = pd.read_csv(block_path, low_memory=False)
    df = df.rename(columns={"LCLid": "household"})
    df["tstp"] = pd.to_datetime(df["tstp"], errors="coerce")
    df = df.dropna(subset=["tstp"]).sort_values(["household", "tstp"]).reset_index(drop=True)

    np.random.seed(seed)
    households = df["household"].unique()
    if len(households) > n_households:
        selected = np.random.choice(households, n_households, replace=False)
        df = df[df["household"].isin(selected)]
        print(f"  kept {len(selected)} of {len(households)} households")

    # Missing readings ("Null" in the raw files): linear interpolation in file order,
    # then the mean for anything left
    df[ENERGY] = pd.to_numeric(df[ENERGY], errors="coerce")
    df[ENERGY] = df[ENERGY].interpolate(limit_direction="both").fillna(df[ENERGY].mean())

    df["tstp"] = df["tstp"].dt.floor("30min")
    df["household"] = df["household"].str.strip().str.upper()

    # Drop households whose ACORN group is unknown (ACORN-U)
    df = df.merge(households_info[["LCLid", "Acorn_grouped"]], left_on="household", right_on="LCLid", how="left")
    df = df[df["Acorn_grouped"].astype(str).str.upper() != "ACORN-U"]

    df["tstp"] = df["tstp"].dt.floor("h")
    return df.groupby(["household", "tstp"])[ENERGY].sum().reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR,
                        help="Unzipped Kaggle dataset (holds halfhourly_dataset/ and informations_households.csv)")
    parser.add_argument("--out", type=Path, default=HOURLY_CSV)
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--households-per-block", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    info = pd.read_csv(args.raw_dir / "informations_households.csv", dtype=str)
    info["LCLid"] = info["LCLid"].str.strip().str.upper()

    block_dir = args.raw_dir / "halfhourly_dataset"
    if not block_dir.is_dir():
        raise FileNotFoundError(f"{block_dir} not found; see data/README.md")
    # The Kaggle archive may nest the blocks one folder deeper
    if not (block_dir / "block_0.csv").exists() and (block_dir / "halfhourly_dataset").is_dir():
        block_dir = block_dir / "halfhourly_dataset"

    parts = [
        process_block(block_dir / f"block_{b}.csv", info, args.households_per_block, args.seed)
        for b in args.blocks
    ]
    out = pd.concat(parts, ignore_index=True).sort_values(["household", "tstp"]).reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {args.out}: {out['household'].nunique()} households, {len(out)} hourly rows, "
          f"{out['tstp'].min()} to {out['tstp'].max()}")


if __name__ == "__main__":
    main()
