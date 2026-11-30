"""Step 5: downstream forecasting utility (Table 6 of the paper).

Each 168-hour window is split into 144 input hours and 24 target hours. Every forecaster is
trained on 6,112 windows, the same number of real windows the generators were trained on, and
tested on the 1,706 real test windows:
    TRTR   train on the 6,112 real training windows
    TSTR   train on the first 6,112 synthetic windows of one generator (in kWh)
Three forecasters, each trained with an L1 loss and seeds 42, 123 and 256:
    Linear              one linear layer
    Gradient boosting   one HistGradientBoostingRegressor per forecast hour
    N-BEATS             3 stacks x 3 blocks, hidden size 256, 4 layers per block

Linear and N-BEATS use a per-time-step StandardScaler fit on each run's own training windows,
so synthetic-data runs never see real-data statistics; 10% of the training windows are held
out for early stopping. Gradient boosting works on raw kWh with its own internal 10% hold-out.
Negative synthetic values (TimeVAE only) are clipped to 0 before training. Predictions are
clipped to >= 0 kWh. Metrics: MAE and RMSE in kWh.

Outputs in results/forecasting/:
    forecast_all_runs.csv    one row per training set, forecaster and seed
    table6_forecasting.csv   mean and std over seeds (Table 6)

Usage (from the repository root):
    python -m scripts.evaluate_forecasting
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lclsynth import paths
from lclsynth.io import GENERATORS, WINDOW_LENGTH, load_global_scaler, load_real, load_synthetic

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [42, 123, 256]
INPUT_LENGTH = 144
FORECAST_HORIZON = WINDOW_LENGTH - INPUT_LENGTH  # 24 hours
HOURS_PER_DAY = 24
N_TRAIN = 6112  # every forecaster trains on this many windows

NN_EPOCHS = 200
NN_BATCH_SIZE = 128
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_VAL_FRAC = 0.1
NN_PATIENCE = 40
NN_MIN_DELTA = 1e-5

GBM_PARAMS = dict(loss="absolute_error", max_iter=300, learning_rate=0.05, early_stopping=True)

FORECASTERS = ["Linear", "Gradient boosting", "N-BEATS"]
METRICS = ["MAE", "RMSE"]
DISPLAY_NAMES = {"diffusionts": "Diffusion-TS", "mctimegan": "TimeGAN", "timevae": "TimeVAE"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_xy(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return windows[:, :INPUT_LENGTH], windows[:, INPUT_LENGTH:]


def inverse_transform_targets(y_scaled: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    mean = scaler.mean_[INPUT_LENGTH:].reshape(1, -1)
    scale = scaler.scale_[INPUT_LENGTH:].reshape(1, -1)
    return (y_scaled * scale + mean).astype(np.float32)


def daily_profile_features(x: np.ndarray) -> np.ndarray:
    """Gradient-boosting features: the 144 inputs plus the per-hour median, mean, max and min of the 6 days."""
    days = x.reshape(len(x), -1, HOURS_PER_DAY)
    return np.hstack([x, np.median(days, 1), days.mean(1), days.max(1), days.min(1)])


def evaluate_forecasts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    t, p = y_true.reshape(-1), y_pred.reshape(-1)
    return {"MAE": float(mean_absolute_error(t, p)), "RMSE": float(np.sqrt(mean_squared_error(t, p)))}


class NBeatsBlock(nn.Module):
    def __init__(self, input_length: int, forecast_horizon: int, hidden_size: int, num_layers: int):
        super().__init__()
        layers, in_dim = [], input_length
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_size), nn.ReLU(), nn.LayerNorm(hidden_size), nn.Dropout(0.1)]
            in_dim = hidden_size
        self.fc = nn.Sequential(*layers)
        self.backcast_head = nn.Linear(hidden_size, input_length)
        self.forecast_head = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, x):
        h = self.fc(x)
        return self.backcast_head(h), self.forecast_head(h)


class NBeats(nn.Module):
    """Generic N-BEATS: stacked fully connected blocks with backcast residuals."""

    def __init__(self, input_length: int, forecast_horizon: int, num_stacks: int = 3,
                 num_blocks_per_stack: int = 3, hidden_size: int = 256, num_layers: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([
            NBeatsBlock(input_length, forecast_horizon, hidden_size, num_layers)
            for _ in range(num_stacks * num_blocks_per_stack)
        ])

    def forward(self, x):
        residual = x
        forecast = torch.zeros(x.size(0), self.blocks[0].forecast_head.out_features, device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


def train_and_predict_nn(make_model, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                         seed: int) -> np.ndarray:
    """Train with an L1 loss and early stopping on a 10% hold-out; return test predictions.
    The model is built after seeding, so its initial weights depend only on the seed."""
    set_seed(seed)
    model = make_model()
    x_tr, x_val, y_tr, y_val = train_test_split(x_train, y_train, test_size=NN_VAL_FRAC, random_state=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)),
                        batch_size=NN_BATCH_SIZE, shuffle=True, generator=g, num_workers=0)
    x_val_t, y_val_t = torch.tensor(x_val).to(DEVICE), torch.tensor(y_val).to(DEVICE)

    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=NN_LR, weight_decay=NN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NN_EPOCHS)
    loss_fn = nn.L1Loss()

    best_val, best_state, patience = float("inf"), None, 0
    for _ in range(NN_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val_t), y_val_t).item()
        if val_loss < best_val - NN_MIN_DELTA:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= NN_PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x_test).to(DEVICE)).cpu().numpy()


def forecast(name: str, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    """Train one forecaster on `train` (kWh) and return kWh predictions for `test`."""
    if name == "Gradient boosting":
        x_tr, y_tr = split_xy(train)
        x_te, _ = split_xy(test)
        f_tr, f_te = daily_profile_features(x_tr), daily_profile_features(x_te)
        pred = np.column_stack([
            HistGradientBoostingRegressor(**GBM_PARAMS, random_state=seed).fit(f_tr, y_tr[:, h]).predict(f_te)
            for h in range(FORECAST_HORIZON)
        ])
        return np.clip(pred, 0, None).astype(np.float32)

    scaler = StandardScaler().fit(train)  # this run's own training windows
    x_tr, y_tr = split_xy(scaler.transform(train).astype(np.float32))
    x_te, _ = split_xy(scaler.transform(test).astype(np.float32))
    if name == "Linear":
        make_model = lambda: nn.Linear(INPUT_LENGTH, FORECAST_HORIZON)  # noqa: E731
    else:
        make_model = lambda: NBeats(INPUT_LENGTH, FORECAST_HORIZON)  # noqa: E731
    pred_scaled = train_and_predict_nn(make_model, x_tr, y_tr, x_te, seed)
    return np.clip(inverse_transform_targets(pred_scaled, scaler), 0, None)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["strategy", "train_data", "forecaster"]
    summary = results.groupby(keys, sort=False)[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generators", nargs="+", default=list(GENERATORS), choices=GENERATORS)
    parser.add_argument("--diffusionts", type=Path, default=paths.DIFFUSIONTS_FAKE)
    parser.add_argument("--mctimegan", type=Path, default=paths.MCTIMEGAN_FAKE)
    parser.add_argument("--timevae", type=Path, default=paths.TIMEVAE_FAKE)
    parser.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.RESULTS_DIR / "forecasting")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {DEVICE}")

    real_train = load_real("train", args.dataset_dir)[..., 0]  # kWh, (6112, 168)
    real_test = load_real("test", args.dataset_dir)[..., 0]    # kWh, (1706, 168)
    if len(real_train) != N_TRAIN:
        raise ValueError(f"expected {N_TRAIN} real training windows, got {len(real_train)}")
    _, y_test = split_xy(real_test)

    train_sets = {"Real": real_train}
    stats = load_global_scaler(args.dataset_dir)
    for gen in args.generators:
        synth = load_synthetic(gen, getattr(args, gen), stats)[..., 0]
        if len(synth) < N_TRAIN:
            raise ValueError(f"{gen}: need at least {N_TRAIN} synthetic windows, got {len(synth)}")
        synth = synth[:N_TRAIN]
        n_neg = int((synth < 0).sum())
        print(f"{DISPLAY_NAMES[gen]}: first {N_TRAIN} windows, {n_neg} negative values clipped to 0")
        train_sets[DISPLAY_NAMES[gen]] = np.clip(synth, 0, None)

    rows = []
    for train_name, train in train_sets.items():
        strategy = "TRTR" if train_name == "Real" else "TSTR"
        for seed in args.seeds:
            for name in FORECASTERS:
                metrics = evaluate_forecasts(y_test, forecast(name, train, real_test, seed))
                rows.append({"strategy": strategy, "train_data": train_name, "forecaster": name, "seed": seed,
                             **metrics})
                print(f"{strategy} {train_name:13s} {name:18s} seed={seed:<4d} "
                      f"MAE {metrics['MAE']:.4f} RMSE {metrics['RMSE']:.4f}")
                pd.DataFrame(rows).to_csv(args.out_dir / "forecast_all_runs.csv", index=False)

    summary = summarise(pd.DataFrame(rows))
    summary.to_csv(args.out_dir / "table6_forecasting.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
