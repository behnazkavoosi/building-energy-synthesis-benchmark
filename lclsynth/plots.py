"""PCA, t-SNE and KDE figures of real vs synthetic windows (Figure 5 of the paper)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

REAL_COLOR = "#E69F00"   # orange
SYNTH_COLOR = "#0072B2"  # blue

PAPER_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.usetex": False,
    "font.size": 14,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.dpi": 300,
}


def embedding_plot(
    real: np.ndarray,
    fake: np.ndarray,
    analysis: str,
    save_path: Path,
    compare: int = 3000,
    seed: int = 42,
) -> None:
    """PCA, t-SNE or KDE of real vs synthetic windows (each window averaged over features).

    analysis: 'pca', 'tsne' or 'kernel'. Saves a PDF.
    """
    n = min(compare, len(real), len(fake))
    idx = np.random.default_rng(seed).permutation(min(len(real), len(fake)))[:n]
    prep_real = real[idx].mean(axis=2)
    prep_fake = fake[idx].mean(axis=2)

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(1, figsize=(5, 4))
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))

        if analysis == "pca":
            pca = PCA(n_components=2)
            pr = pca.fit_transform(prep_real)
            pf = pca.transform(prep_fake)
            ax.scatter(pr[:, 0], pr[:, 1], c=REAL_COLOR, s=15, alpha=0.3, label="Real")
            ax.scatter(pf[:, 0], pf[:, 1], c=SYNTH_COLOR, s=15, alpha=0.3, label="Synthetic")
            var = pca.explained_variance_ratio_ * 100  # of the real windows, on which PCA is fit
            ax.set_xlabel(f"PC 1 ({var[0]:.1f}% var.)")
            ax.set_ylabel(f"PC 2 ({var[1]:.1f}% var.)")
        elif analysis == "tsne":
            emb = TSNE(
                n_components=2, perplexity=40, max_iter=1000, random_state=seed, init="pca",
            ).fit_transform(np.concatenate([prep_real, prep_fake], axis=0))
            ax.scatter(emb[:n, 0], emb[:n, 1], c=REAL_COLOR, s=15, alpha=0.3, label="Real")
            ax.scatter(emb[n:, 0], emb[n:, 1], c=SYNTH_COLOR, s=15, alpha=0.3, label="Synthetic")
            ax.set_xlabel("t-SNE 1")
            ax.set_ylabel("t-SNE 2")
        elif analysis == "kernel":
            sns.kdeplot(prep_real.flatten(), ax=ax, linewidth=2, label="Real", color=REAL_COLOR)
            sns.kdeplot(prep_fake.flatten(), ax=ax, linewidth=2, linestyle="--",
                        label="Synthetic", color=SYNTH_COLOR)
            ax.set_xlabel("Consumption (kWh)")
            ax.set_ylabel("Density")
            ax.set_ylim(0, 1.6)
        else:
            raise ValueError(f"Unknown analysis {analysis!r}; choose 'pca', 'tsne' or 'kernel'.")

        ax.legend(framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(save_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
