"""data_processing.py: load the CSV inputs and scale pre-windowed data for MC-TimeGAN."""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def loading(*files: str):
    """Load CSV files into DataFrames (one DataFrame per file, a tuple for several)."""
    return_list = []
    for file_name in files:
        data = pd.read_csv(file_name)
        print(f'Shape of "{file_name}": {data.shape}')
        return_list.append(data)
    return return_list.pop() if len(return_list) == 1 else tuple(return_list)


def prepare_prewindowed_data(
    *inputs: Tuple,
    horizon: int,
    shuffle_stack: bool = True,
    random_state: Optional[int] = None,
):
    """Like `preparing`, but for data that is already cut into windows.

    The data input has shape (N, T): one row per window. It is min-max scaled per
    time step and returned as (N, T, 1). Labels of shape (N,) or (N, C) are repeated
    `horizon` times along the time axis to (N, T, C).
    Returns [data, max_val, min_val] for the scaled input and [labels] for the other.
    """
    if len(inputs) > 2:
        raise ValueError(
            "Only one input (data) or two inputs (data and labels) are allowed"
        )

    return_list = []
    shuffle_idx = None

    for data, bool_scale in inputs:
        data_np = np.asarray(data)

        if bool_scale:
            scaler = MinMaxScaler().fit(data_np)
            data_np = scaler.transform(data_np)
            max_val = scaler.data_max_
            min_val = scaler.data_min_

            if data_np.ndim != 2:
                raise ValueError(f"Expected 2D data input (N, T), got shape {data_np.shape}")

            data_stack = data_np[:, :, np.newaxis].astype(np.float32)

            if shuffle_stack:
                if shuffle_idx is None:
                    rng = np.random.default_rng(random_state)
                    shuffle_idx = rng.permutation(len(data_stack))
                data_stack = data_stack[shuffle_idx]

            return_list.extend([data_stack, max_val, min_val])

        else:
            if data_np.ndim == 1:
                data_np = data_np[:, np.newaxis]

            if data_np.ndim != 2:
                raise ValueError(f"Expected 1D or 2D label input, got shape {data_np.shape}")

            # (N, C) -> (N, T, C)
            data_stack = np.repeat(data_np[:, np.newaxis, :], repeats=horizon, axis=1).astype(np.float32)

            if shuffle_stack:
                if shuffle_idx is None:
                    rng = np.random.default_rng(random_state)
                    shuffle_idx = rng.permutation(len(data_stack))
                data_stack = data_stack[shuffle_idx]

            return_list.append(data_stack)

    return return_list
