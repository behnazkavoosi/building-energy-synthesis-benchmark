"""Top up the TimeVAE prior samples to a target number of windows.

vae_pipeline.py trains on 90% of the training windows and draws as many samples as it trained on
(5,500 for the 6,112 LCL training windows). Table 6 trains every forecaster on 6,112 windows, so
this script loads the saved model and scaler, draws the missing windows from the prior with a
fixed seed, and writes <vae>_<dataset>_prior_samples_<target>.npz next to the original file.
The first windows of the new file are the pipeline's own samples, unchanged.

Usage (from models/timeVAE-pytorch):
    python src/sample_more.py --target 6112
"""
import argparse
import os

import joblib
import numpy as np
import torch

import paths
from data_utils import get_npz_data, inverse_transform_data, save_data
from vae.timevae import TimeVAE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="london_smart_meters_train")
    parser.add_argument("--vae_type", default="timeVAE")
    parser.add_argument("--target", type=int, default=6112)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    model_dir = os.path.join(paths.MODELS_DIR, args.dataset)
    gen_dir = os.path.join(paths.GEN_DATA_DIR, args.dataset)
    original = get_npz_data(os.path.join(gen_dir, f"{args.vae_type}_{args.dataset}_prior_samples.npz"))
    n_extra = args.target - len(original)
    if n_extra < 0:
        raise ValueError(f"already {len(original)} samples, more than --target {args.target}")

    vae = TimeVAE.load(model_dir)
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    extra = inverse_transform_data(vae.get_prior_samples(num_samples=n_extra), scaler)

    out = os.path.join(gen_dir, f"{args.vae_type}_{args.dataset}_prior_samples_{args.target}.npz")
    save_data(np.concatenate([original, extra]), out)
    print(f"{len(original)} pipeline samples + {n_extra} new samples -> {out}")


if __name__ == "__main__":
    main()
