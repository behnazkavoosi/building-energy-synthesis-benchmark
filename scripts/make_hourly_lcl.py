"""Step 1: build the hourly London smart meter file used in the paper.

From the London Datastore download "SmartMeter Energy Consumption Data in London Households"
(UK Power Networks, Low Carbon London), version "low-carbon-london-data-168-files":
- keeps the 100 households listed in scripts/lcl_households.txt,
- fills missing readings ("Null") by linear interpolation,
- drops households in ACORN-U (unknown socio-economic group) if the file has an Acorn column,
- sums each pair of half-hours into hourly kWh.

Output: one long CSV with columns household, tstp, energy(kWh/hh).
The energy column keeps its historical name but holds kWh per HOUR.

Usage (from the repository root):
    python -m scripts.make_hourly_lcl --raw-dir data/raw/lcl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lclsynth.paths import HOURLY_CSV, RAW_DIR

ENERGY = "energy(kWh/hh)"
HOUSEHOLDS_FILE = Path(__file__).with_name("lcl_households.txt")


def read_households(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {ln.strip().upper() for ln in lines if ln.strip() and not ln.startswith("#")}


def find_column(columns, prefix: str) -> str:
    for c in columns:
        if c.strip().lower().startswith(prefix.lower()):
            return c
    raise KeyError(f"no column starting with {prefix!r} in {list(columns)}")


def read_raw(files: list[Path], households: set[str], chunksize: int = 2_000_000) -> pd.DataFrame:
    """Read the Datastore CSV(s) in chunks and keep only the listed households."""
    parts = []
    for f in files:
        print(f"Reading {f.name} ...")
        header = pd.read_csv(f, nrows=0).columns
        cols = {"household": find_column(header, "LCLid"),
                "tstp": find_column(header, "DateTime"),
                ENERGY: find_column(header, "KWH")}
        acorn = [c for c in header if c.strip().lower() == "acorn_grouped"]
        usecols = list(cols.values()) + acorn
        for chunk in pd.read_csv(f, usecols=usecols, dtype=str, chunksize=chunksize):
            chunk = chunk.rename(columns={v: k for k, v in cols.items()})
            chunk = chunk.rename(columns={c: "Acorn_grouped" for c in acorn})
            chunk["household"] = chunk["household"].str.strip().str.upper()
            chunk = chunk[chunk["household"].isin(households)]
            if len(chunk):
                parts.append(chunk)
    if not parts:
        raise ValueError("none of the listed households were found; check --raw-dir")
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR,
                        help="Folder with the unzipped London Datastore CSV file(s); searched recursively")
    parser.add_argument("--households", type=Path, default=HOUSEHOLDS_FILE)
    parser.add_argument("--out", type=Path, default=HOURLY_CSV)
    args = parser.parse_args()

    files = sorted(args.raw_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {args.raw_dir}; see data/README.md")
    households = read_households(args.households)

    df = read_raw(files, households)
    df["tstp"] = pd.to_datetime(df["tstp"].str.strip(), errors="coerce")
    df = df.dropna(subset=["tstp"]).sort_values(["household", "tstp"]).reset_index(drop=True)
    missing = sorted(households - set(df["household"]))
    if missing:
        print(f"Warning: {len(missing)} listed households not found: {missing[:5]} ...")

    # Missing readings ("Null" in the raw files): linear interpolation in file order,
    # then the mean for anything left
    df[ENERGY] = pd.to_numeric(df[ENERGY].str.strip(), errors="coerce")
    df[ENERGY] = df[ENERGY].interpolate(limit_direction="both").fillna(df[ENERGY].mean())

    # Drop households whose ACORN group is unknown (ACORN-U)
    if "Acorn_grouped" in df:
        df = df[df["Acorn_grouped"].astype(str).str.strip().str.upper() != "ACORN-U"]

    df["tstp"] = df["tstp"].dt.floor("30min").dt.floor("h")
    out = df.groupby(["household", "tstp"])[ENERGY].sum().reset_index()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved {args.out}: {out['household'].nunique()} households, {len(out)} hourly rows, "
          f"{out['tstp'].min()} to {out['tstp'].max()}")


if __name__ == "__main__":
    main()
