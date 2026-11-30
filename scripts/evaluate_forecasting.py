"""Step 5: downstream forecasting utility (Table 6 of the paper).

Each 168-hour window is split into 144 input hours and 24 target hours. An N-BEATS model
is trained for each strategy and seed:
    TRTR       train on 2,000 real windows, test on real
    TSTR       train on 2,000 synthetic windows, test on real
    TSTS       train on 2,000 synthetic windows, test on 2,000 held-out synthetic windows
    TRTS       train on 2,000 real windows, test on the same held-out synthetic windows
A reference row, Naive, forecasts each real test day as the hour-by-hour median of the
6 input days (no training), to show how much the trained models add.
All data are in kWh before scaling. One StandardScaler (per time step) is fit on the
2,000 real training windows and applied to every set. MASE is always normalised by the
lag-1 naive error on the real training targets.

Outputs in results/forecasting/:
    forecast_all_seeds.csv   one row per strategy, generator and seed
    table6_forecasting.csv   mean and std over seeds, and % change vs TRTR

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

REAL_TRAIN_SIZE = 2000   # TRTR, TRTS
SYNTH_TRAIN_SIZE = 2000  # TSTR, TSTS
SYNTH_TEST_SIZE = 2000   # held-out synthetic test set for TSTS and TRTS

NN_EPOCHS = 200
NN_BATCH_SIZE = 128
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_VAL_FRAC = 0.1
NN_PATIENCE = 40
NN_MIN_DELTA = 1e-5

METRICS = ["MAE", "RMSE", "MASE", "sMAPE_percent"]
STRATEGY_ORDER = {"Naive": -1, "TRTR": 0, "TSTR": 1, "TSTS": 2, "TRTS": 3}
HOURS_PER_DAY = 24


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sample_n(arr: np.ndarray, n: int, seed: int) -> np.ndarray:
    idx = np.random.default_rng(seed).choice(len(arr), size=n, replace=False)
    idx.sort()  # keep the original order
    return arr[idx]


def split_xy(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return windows[:, :INPUT_LENGTH], windows[:, INPUT_LENGTH:]


def inverse_transform_targets(y_scaled: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    mean = scaler.mean_[INPUT_LENGTH:].reshape(1, -1)
    scale = scaler.scale_[INPUT_LENGTH:].reshape(1, -1)
    return (y_scaled * scale + mean).astype(np.float32)


def median_profile_forecast(x: np.ndarray) -> np.ndarray:
    """Forecast the next day as the hour-by-hour median of the input days."""
    return np.median(x.reshape(len(x), -1, HOURS_PER_DAY), axis=1)


def evaluate_forecasts(y_true: np.ndarray, y_pred: np.ndarray, y_train_real: np.ndarray) -> dict:
    t, p = y_true.reshape(-1), y_pred.reshape(-1)
    mae = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    smape = np.mean(2.0 * np.abs(t - p) / (np.abs(t) + np.abs(p) + 1e-6)) * 100.0
    y_train = y_train_real.reshape(-1)
    naive_mae = np.mean(np.abs(y_train[1:] - y_train[:-1]))
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MASE": float(mae / (naive_mae + 1e-6)),
        "sMAPE_percent": float(smape),
    }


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


def train_and_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int) -> np.ndarray:
    set_seed(seed)
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=NN_VAL_FRAC, random_state=seed, shuffle=True,
    )
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)),
        batch_size=NN_BATCH_SIZE, shuffle=True, generator=g, num_workers=0,
    )
    x_val_t = torch.tensor(x_val).to(DEVICE)
    y_val_t = torch.tensor(y_val).to(DEVICE)

    model = NBeats(x_train.shape[1], y_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=NN_LR, weight_decay=NN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NN_EPOCHS)
    loss_fn = nn.HuberLoss(delta=1.0)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(NN_EPOCHS):
        model.train()
        train_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val_t), y_val_t).item()
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1:03d} | train {train_loss / len(loader.dataset):.6f} | val {val_loss:.6f}")

        if val_loss < best_val - NN_MIN_DELTA:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= NN_PATIENCE:
                print(f"  early stop at epoch {epoch + 1} | best val {best_val:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x_test).to(DEVICE)).cpu().numpy()


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    summary = results.groupby(["strategy", "generative_model"])[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()

    base = summary[(summary["strategy"] == "TRTR") & (summary["generative_model"] == "none")].iloc[0]
    for m in METRICS:
        summary[f"{m}_delta_pct"] = (summary[f"{m}_mean"] - base[f"{m}_mean"]) / base[f"{m}_mean"] * 100.0

    summary["_order"] = summary["strategy"].map(STRATEGY_ORDER)
    return summary.sort_values(["_order", "MAE_mean"]).drop(columns="_order").reset_index(drop=True)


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

    # Real data (kWh, shape (N, 168))
    set_seed(args.seeds[0])
    real_train_full = load_real("train", args.dataset_dir)[..., 0]
    real_test = load_real("test", args.dataset_dir)[..., 0]
    real_train = sample_n(real_train_full, REAL_TRAIN_SIZE, seed=args.seeds[0])

    scaler = StandardScaler().fit(real_train)

    def scale(a):
        return scaler.transform(a).astype(np.float32)

    _, y_train_real = split_xy(real_train)

    experiments = [("TRTR", "none", scale(real_train), scale(real_test), real_test)]

    # Synthetic data, converted to kWh: first 2,000 windows for training, next 2,000 for testing
    stats = load_global_scaler(args.dataset_dir)
    for gen in args.generators:
        synth = load_synthetic(gen, getattr(args, gen), stats)[..., 0]
        if len(synth) < SYNTH_TRAIN_SIZE:
            raise ValueError(f"{gen}: need at least {SYNTH_TRAIN_SIZE} synthetic windows, got {len(synth)}")
        s_train = synth[:SYNTH_TRAIN_SIZE]
        s_test = synth[SYNTH_TRAIN_SIZE:SYNTH_TRAIN_SIZE + SYNTH_TEST_SIZE]
        print(f"{gen}: {len(s_train)} train / {len(s_test)} held-out synthetic windows")
        experiments += [
            ("TSTR", gen, scale(s_train), scale(real_test), real_test),
            ("TSTS", gen, scale(s_train), scale(s_test), s_test),
            ("TRTS", gen, scale(real_train), scale(s_test), s_test),
        ]
    experiments.sort(key=lambda e: STRATEGY_ORDER[e[0]])

    # Naive reference on the real test set (deterministic; repeated per seed so it summarises like the rest)
    x_real_test, y_real_test = split_xy(real_test)
    naive_metrics = evaluate_forecasts(y_real_test, median_profile_forecast(x_real_test), y_train_real)

    rows = []
    for seed in args.seeds:
        rows.append({"strategy": "Naive", "generative_model": "none", "seed": seed, "n_train": 0, **naive_metrics})
        for strategy, gen, train_scaled, test_scaled, test_raw in experiments:
            print(f"\n--- seed={seed} | {strategy} | {gen} ---")
            x_train, y_train = split_xy(train_scaled)
            x_test, _ = split_xy(test_scaled)
            _, y_test = split_xy(test_raw)

            y_pred_scaled = train_and_predict(x_train, y_train, x_test, seed)
            y_pred = np.clip(inverse_transform_targets(y_pred_scaled, scaler), 0, None)
            rows.append({
                "strategy": strategy, "generative_model": gen, "seed": seed, "n_train": len(train_scaled),
                **evaluate_forecasts(y_test, y_pred, y_train_real),
            })
            pd.DataFrame(rows).to_csv(args.out_dir / "forecast_all_seeds.csv", index=False)

    results = pd.DataFrame(rows)
    summary = summarise(results)
    summary.to_csv(args.out_dir / "table6_forecasting.csv", index=False)

    print("\n" + summary.to_string(index=False))
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
