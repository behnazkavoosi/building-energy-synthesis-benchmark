# Generators

Each folder is a trimmed copy of the original repository (see the upstream link for its
documentation), kept under its own MIT licence
(see the `LICENSE` file in each folder). Only the code needed to train each model and draw
samples for the paper is kept; tutorials, notebooks, bundled datasets, pretrained weights,
other model variants and plotting utilities were removed. All other changes are listed below.

| Folder | Upstream | Commit |
|---|---|---|
| `Diffusion-TS/` | <https://github.com/Y-debug-sys/Diffusion-TS> | `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5` |
| `MC-TimeGAN/` | <https://github.com/KIT-IAI/MC-TimeGAN> | `927f5c658ae160000f31a995511519d55b20a929` |
| `timeVAE-pytorch/` | <https://github.com/wangyz1999/timeVAE-pytorch> | `7f8193051924d89fa16ecb6e8cdfff7622e950da` |

## Changes

**Diffusion-TS**
- Added `Config/lcl.yaml` (168-hour windows, one feature) and `Data/lcl_dataset.py`, which
  loads pre-windowed data already scaled to [-1, 1].
- `engine/solver.py`: `np.row_stack` replaced by `np.vstack` (removed in recent NumPy).
- Removed: other dataset configs and loaders, the classifier, ts2vec and the evaluation utilities.

**MC-TimeGAN**
- `helper/data_processing.py`: kept `loading()`; added `prepare_prewindowed_data()` for data that
  is already one row per window (replaces the original `preparing()`, which slices a long series).
- `__main__.py`: uses `prepare_prewindowed_data()`; the [0, 1] scaler is fit per time step, so the
  inverse transform is broadcast over the window; the output folder is created if missing.
- Removed: plotting (`helper/metrics.py` and the figures in `__main__.py`) and the power-grid
  helpers (`grid_manager.py`, `label_processing.py`, `evaluation_processing.py`).

**timeVAE-pytorch**
- `src/vae_pipeline.py`: trains TimeVAE and saves prior samples; options `--dataset`,
  `--data_dir`, `--epochs` (the upstream script hard-codes 200 epochs).
- `src/config/hyperparameters.yaml`: TimeVAE settings from the paper (latent 8, hidden layers
  64-128-256, reconstruction weight 5.0, batch size 16).
- Added `src/sample_more.py`: loads the saved model and draws extra prior samples, so that the
  sample file reaches a target size (6,112 windows for Table 6).
- Removed upstream README and requirements files; see the top-level README and requirements.txt.
- Removed: the dense and convolutional VAE variants and the plotting module.
