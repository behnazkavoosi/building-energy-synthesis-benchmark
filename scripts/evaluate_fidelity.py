"""Step 4: data fidelity of the synthetic windows (Table 5 and Figure 5 of the paper).

For each generator, real test windows and synthetic windows are compared in kWh on the
first N windows of each set, N = min(#real test windows, #synthetic windows).
Metrics: KL divergence (both directions), MMD (RBF kernel), discriminative score (mean and std
over ten classifier seeds), ACF L2 distance (lags 0-24), P95 and P99 error.

Outputs in results/fidelity/:
    table5_fidelity.csv                  one row per generator
    <generator>_{tsne,pca,kde}.pdf       Figure 5 panels

Usage (from the repository root):
    python -m scripts.evaluate_fidelity
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lclsynth import paths, plots
from lclsynth.io import GENERATORS, load_global_scaler, load_real, load_synthetic
from lclsynth.metrics import all_metrics

DISPLAY_NAMES = {"diffusionts": "Diffusion-TS", "mctimegan": "TimeGAN", "timevae": "TimeVAE"}
COLUMNS = ["kl_real_fake", "kl_fake_real", "mmd", "d_score", "d_score_std", "acf_l2", "p95_error", "p99_error"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generators", nargs="+", default=list(GENERATORS), choices=GENERATORS)
    parser.add_argument("--diffusionts", type=Path, default=paths.DIFFUSIONTS_FAKE)
    parser.add_argument("--mctimegan", type=Path, default=paths.MCTIMEGAN_FAKE)
    parser.add_argument("--timevae", type=Path, default=paths.TIMEVAE_FAKE)
    parser.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "fidelity")
    parser.add_argument("--no-plots", action="store_true", help="Skip Figure 5 (t-SNE takes a few minutes)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats = load_global_scaler(args.dataset_dir)
    real_all = load_real("test", args.dataset_dir)

    rows = []
    for gen in args.generators:
        fake = load_synthetic(gen, getattr(args, gen), stats)
        n = min(len(real_all), len(fake))
        real, fake = real_all[:n], fake[:n]
        print(f"\n=== {DISPLAY_NAMES[gen]}: {n} real vs {n} synthetic windows ===")

        res = all_metrics(real, fake)
        rows.append({"model": DISPLAY_NAMES[gen], **{k: res[k] for k in COLUMNS}})
        for k in COLUMNS:
            print(f"  {k:<14} {res[k]:.4f}")

        if not args.no_plots:
            for analysis, suffix in (("tsne", "tsne"), ("pca", "pca"), ("kernel", "kde")):
                plots.embedding_plot(real, fake, analysis, args.out_dir / f"{gen}_{suffix}.pdf", compare=n)

    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "table5_fidelity.csv", index=False)
    print("\n=== Table 5 ===")
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
