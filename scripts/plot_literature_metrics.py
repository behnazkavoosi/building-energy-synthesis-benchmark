"""Bar charts of how often each evaluation metric appears in the reviewed papers.

The counts come from the literature review in the paper and are typed in below.

Usage (from the repository root):
    python -m scripts.plot_literature_metrics
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lclsynth.paths import RESULTS_DIR  # noqa: E402

FORECAST_METRICS = [
    ("RMSE", 14), ("MAE", 14), ("MAPE", 10), ("R2", 4), ("CV-RMSE", 2),
]
FIDELITY_METRICS = [
    ("RMSE", 14), ("KL Div.", 11), ("MMD", 8), ("Summary Stats", 8), ("JS Distance", 8),
    ("Autocorr.", 8), ("Wasserstein", 7), ("MAE", 6), ("Pearson's r", 5), ("KS Distance", 5),
    ("Fréchet", 4), ("FID", 3), ("ADMD", 2), ("R2", 2), ("DTW", 2), ("EMD", 2),
]

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "svg.fonttype": "none",
}


def save_barh(metrics, color, title, x_max, save_path: Path) -> None:
    metrics = sorted(metrics, key=lambda m: m[1], reverse=True)
    labels, values = zip(*metrics)
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8, len(labels) * 0.35 + 0.5))
    ax.barh(y, values, color=color, alpha=0.85, height=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Papers")
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_title(title, loc="center", fontweight="bold")
    fig.tight_layout(pad=0.5)
    fig.savefig(save_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    x_max = max(v for _, v in FORECAST_METRICS + FIDELITY_METRICS) + 1.5
    with plt.rc_context(STYLE):
        save_barh(FORECAST_METRICS, "#4C72B0", "(a) Forecasting Metrics", x_max,
                  args.out_dir / "metrics_forecasting.svg")
        save_barh(FIDELITY_METRICS, "#DD8452", "(b) Fidelity Metrics", x_max,
                  args.out_dir / "metrics_fidelity.svg")


if __name__ == "__main__":
    main()
