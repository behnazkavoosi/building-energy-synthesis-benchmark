
import numpy as np
import torch
from torch.utils.data import Dataset


class LCLDataset(Dataset):
    """Pre-windowed data from a .npy file of shape (N, T, C), already scaled to [-1, 1]."""

    def __init__(self, data_path, output_dir=None):
        self.data = np.load(data_path).astype(np.float32)

        self.window = self.data.shape[1]
        self.var_num = self.data.shape[2]

        self.auto_norm = False
        self.output_dir = output_dir

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        return torch.from_numpy(x)
