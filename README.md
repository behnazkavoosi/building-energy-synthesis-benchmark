# Generative models for building energy data synthesis: benchmark code

Code for the benchmark in Section 5 of *Generative Models for Building Energy Data Synthesis:
A Survey* (Kavoosighafi et al.). It compares one model from each generative family on the
Low Carbon London smart meter data:

- **TimeGAN** (GAN), using the [MC-TimeGAN](https://github.com/KIT-IAI/MC-TimeGAN) implementation without class labels,
- **TimeVAE** (VAE),
- **Diffusion-TS** (diffusion model).

| Paper item | Produced by |
|---|---|
| Figure 4: metrics used in the surveyed works | `scripts/plot_literature_metrics.py` |
| Section 5.1: data preparation (6,112 train / 1,706 test windows) | `scripts/make_hourly_lcl.py`, `scripts/prepare_windows.py` |
| Section 5.1: model training | `models/` |
| Table 5: data fidelity | `scripts/evaluate_fidelity.py` |
| Figure 5: t-SNE, PCA, KDE | `scripts/evaluate_fidelity.py` |
| Table 6: forecasting (TRTR, TSTR, TSTS, TRTS) | `scripts/evaluate_forecasting.py` |

## Repository layout

```
lclsynth/       shared code: paths, loading (everything in kWh), metrics, Figure 5 plots
scripts/        data preparation, evaluation and the Figure 4 chart
models/         trimmed copies of the three generators (changes listed in models/README.md)
data/           not tracked; see data/README.md
results/        not tracked; written by the scripts
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Diffusion-TS needs a CUDA GPU. Download the dataset as described in [data/README.md](data/README.md).
Run every `python -m scripts.…` command from the repository root.

## 1. Prepare the data

```bash
python -m scripts.make_hourly_lcl      # -> data/interim/lcl_hourly.csv
python -m scripts.prepare_windows      # -> data/prepared/london_smart_meters/
```

- **Households**: Kaggle half-hourly blocks 0 and 1 (50 households each, 100 in total),
  households with ACORN group "ACORN-U" removed, half-hours summed to hourly kWh.
- **Windows**: non-overlapping windows of 168 hours (one week). Missing values are filled by
  time interpolation; a window is dropped if more than 5% of it was missing or if it is nearly
  flat (std < 0.05 kWh, range < 0.15 kWh or mean absolute step < 0.02 kWh).
- **Split**: season-aware block split, 80/20, seed 42: 6,112 training and 1,706 test windows.
- **Scaling**: one min-max scaler to [-1, 1] fit on the training windows, used for TimeVAE and
  Diffusion-TS. TimeGAN takes kWh and scales to [0, 1] internally.

## 2. Train the generators and sample

Each command writes its samples where steps 3 and 4 look for them.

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
# -> outputs/gen_data/london_smart_meters_train/timeVAE_london_smart_meters_train_prior_samples.npz
```

**Diffusion-TS** (GPU), from `models/Diffusion-TS` (settings in `Config/lcl.yaml`; batch size 128
with gradient accumulation over 2 steps):

```bash
python main.py --name lcl --config_file Config/lcl.yaml --gpu 0 --train
python main.py --name lcl --config_file Config/lcl.yaml --gpu 0 --sample 0 --milestone 10
# -> OUTPUT/lcl/ddpm_fake_lcl.npy
```

## 3. Data fidelity: Table 5 and Figure 5

```bash
python -m scripts.evaluate_fidelity      # -> results/fidelity/
```

Real and synthetic windows are compared in kWh on the first N windows of each set,
N = min(1,706, number of synthetic windows). MMD is the square root of the unbiased MMD²
estimate with an RBF kernel (median-heuristic bandwidth). The discriminative score comes from
an MLP classifier and changes by about ±0.01 between library versions; the other metrics are
deterministic.

## 4. Forecasting utility: Table 6

```bash
python -m scripts.evaluate_forecasting   # -> results/forecasting/
```

N-BEATS (3 stacks × 3 blocks, hidden size 256, 4 layers) forecasts the last 24 hours of each
window from the first 144. Every strategy trains on 2,000 windows:

| Strategy | Train | Test |
|---|---|---|
| TRTR | 2,000 real | real test set |
| TSTR | 2,000 synthetic | real test set |
| TSTS | 2,000 synthetic | 2,000 other synthetic |
| TRTS | 2,000 real | the same 2,000 other synthetic |
| Naive | no training: each hour of the forecast day is the median of that hour over the 6 input days | real test set |

One `StandardScaler`, fit on the real training windows, is applied to every set. Predictions are
transformed back to kWh before computing MAE, RMSE, MASE and sMAPE. Results are the mean over
seeds 42, 123 and 256.

## 5. Figure 4

```bash
python -m scripts.plot_literature_metrics   # -> results/figures/
```

The counts come from the literature review and are typed into the script.

## Citation

```bibtex
@article{Kavoosighafi2026,
title = {Generative Models for Building Energy Data Synthesis: A Survey},
note = {under review},
author = {Behnaz Kavoosighafi and Maria Eidenskog and Wiktoria Glad and Katerina Vrotsou}
}
```

Please also cite TimeGAN / MC-TimeGAN, TimeVAE and Diffusion-TS (links in
[models/README.md](models/README.md)) and the London smart meter data.

## License

The code in `lclsynth/` and `scripts/` is released under the MIT License (see [LICENSE](LICENSE)).
The folders under `models/` keep their original MIT licences.
