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

## Training and sampling

Run each command from the model's folder. Each one writes its samples where the evaluation
scripts look for them (`lclsynth/paths.py`).

**TimeGAN** (MC-TimeGAN), from `models/MC-TimeGAN`:

```bash
python __main__.py \
  --data   ../../data/prepared/london_smart_meters/mctimegan/london_smart_meters_train.csv \
  --labels ../../data/prepared/london_smart_meters/mctimegan/london_smart_meters_train_labels.csv \
  --horizon 168 --hidden_dim 24 --num_layers 2 --epochs 2000 --batch_size 128 --learning_rate 5e-4 \
  --csv_filename helper/synthetic_data/london_smart_meters_fake.csv
```

**TimeVAE**, from `models/timeVAE-pytorch` (hyperparameters in `src/config/hyperparameters.yaml`):

```bash
python src/vae_pipeline.py --data_dir ../../data/prepared/london_smart_meters/timevae --epochs 2000
python src/sample_more.py --target 6112
```

The pipeline holds out 10% of the training windows for validation and draws as many samples as
it trained on (5,500). `sample_more.py` draws the missing 612 windows from the saved model
(seed 2026), so that Table 6 can train on 6,112 TimeVAE windows.

**Diffusion-TS** (GPU), from `models/Diffusion-TS` (settings in `Config/lcl.yaml`; batch size 128
with gradient accumulation over 2 steps):

```bash
python main.py --name lcl --config_file Config/lcl.yaml --gpu 0 --train
python main.py --name lcl --config_file Config/lcl.yaml --gpu 0 --sample 0 --milestone 10
```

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
