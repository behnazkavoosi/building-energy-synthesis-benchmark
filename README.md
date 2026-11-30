# Generative models for building energy data synthesis: benchmark code

This repository holds the benchmark from *Generative Models for Building Energy Data Synthesis:
A Survey* (Kavoosighafi et al.). The survey reviews generative models for building energy
time series and the metrics used to evaluate them. The benchmark (Section 5) trains one model
from each generative family on the same smart meter data and compares them on data fidelity
(Table 5, Figure 5) and on forecasting utility (Table 6). The code for Figure 4, the metrics
used in the surveyed works, is also included.

## Dataset

[Smart meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
(Low Carbon London trial, UK Power Networks). We use 100 households (Kaggle half-hourly
blocks 0 and 1, ACORN-U removed), aggregated to hourly kWh and cut into non-overlapping
one-week windows of 168 hours. A season-aware 80/20 split gives 6,112 training and 1,706 test
windows. The data are not included; [data/README.md](data/README.md) explains where to put
the download.

## Models tested

| Family | Model | Code |
|---|---|---|
| GAN | TimeGAN, via [MC-TimeGAN](https://github.com/KIT-IAI/MC-TimeGAN) without class labels | `models/MC-TimeGAN/` |
| VAE | [TimeVAE](https://github.com/wangyz1999/timeVAE-pytorch) | `models/timeVAE-pytorch/` |
| Diffusion | [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) | `models/Diffusion-TS/` |

Each folder is a trimmed copy of the upstream code under its MIT licence; the changes are listed
in [models/README.md](models/README.md). All three generators are trained on the 6,112
training windows.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Diffusion-TS needs a CUDA GPU. Run the steps below from the repository root, except step 2,
which runs inside each model folder.

1. Prepare the data: `python -m scripts.make_hourly_lcl`, then `python -m scripts.prepare_windows`.
2. Train the generators and draw samples, with the commands in
   [models/README.md](models/README.md#training-and-sampling).
3. Fidelity, Table 5 and Figure 5: `python -m scripts.evaluate_fidelity`.
4. Forecasting, Table 6: `python -m scripts.evaluate_forecasting` (about 1.5–2 h on CPU).
5. Figure 4: `python -m scripts.plot_literature_metrics`.

Outputs are written to `results/`.

## Results

| Model | MMD ↓ | Discriminative score ↓ | Forecast MAE, trained on synthetic data ↓ |
|---|---|---|---|
| Diffusion-TS | 0.058 | 0.180 | 0.307 |
| TimeGAN | 0.167 | 0.487 | 0.416 |
| TimeVAE | 0.220 | 0.493 | 0.337 |

Fidelity is measured on 1,706 windows in kWh. The forecast MAE (kWh) is for gradient boosting
predicting the last 24 hours of each real test window from the first 144, trained on 6,112
windows, mean over 3 seeds. For reference, training on the 6,112 real windows gives 0.290, and
a naive median-profile forecast gives 0.317. Diffusion-TS is closest to the real data on every
measure; the full tables are in the paper.

## Citation

```bibtex
@article{Kavoosighafi2026,
title = {Generative Models for Building Energy Data Synthesis: A Survey},
note = {under review},
author = {Behnaz Kavoosighafi and Maria Eidenskog and Wiktoria Glad and Katerina Vrotsou}
}
```

Please also cite TimeGAN / MC-TimeGAN, TimeVAE, Diffusion-TS and the London smart meter data.
The code in `lclsynth/` and `scripts/` is released under the MIT License ([LICENSE](LICENSE)).
