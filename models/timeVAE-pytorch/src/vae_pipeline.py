"""Train TimeVAE on the prepared windows and save prior samples.

Run from models/timeVAE-pytorch:
    python src/vae_pipeline.py --data_dir ../../data/prepared/london_smart_meters/timevae
"""
import argparse
import os

import paths
from data_utils import (
    inverse_transform_data,
    load_data,
    load_yaml_file,
    save_data,
    save_scaler,
    scale_data,
    split_data,
)
from vae.vae_utils import get_prior_samples, instantiate_vae_model, save_vae_model, train_vae


def run_vae_pipeline(dataset_name: str, data_dir: str, max_epochs: int, vae_type: str = "timeVAE") -> None:
    # Load data, hold out 10% for validation, scale with a MinMax scaler fit on the training part
    data = load_data(data_dir=data_dir, dataset=dataset_name)
    train_data, valid_data = split_data(data, valid_perc=0.1, shuffle=True)
    scaled_train_data, scaled_valid_data, scaler = scale_data(train_data, valid_data)

    # Build and train the model
    hyperparameters = load_yaml_file(paths.HYPERPARAMETERS_FILE_PATH)[vae_type]
    _, sequence_length, feature_dim = scaled_train_data.shape
    vae_model = instantiate_vae_model(
        vae_type=vae_type,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        **hyperparameters,
    )
    train_vae(vae=vae_model, train_data=scaled_train_data, max_epochs=max_epochs, verbose=1)

    model_save_dir = os.path.join(paths.MODELS_DIR, dataset_name)
    save_scaler(scaler=scaler, dir_path=model_save_dir)
    save_vae_model(vae=vae_model, dir_path=model_save_dir)

    # Sample as many windows as there are training windows, undo the internal scaling, save
    prior_samples = get_prior_samples(vae_model, num_samples=train_data.shape[0])
    save_data(
        data=inverse_transform_data(prior_samples, scaler),
        output_file=os.path.join(paths.GEN_DATA_DIR, dataset_name, f"{vae_type}_{dataset_name}_prior_samples.npz"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TimeVAE and save prior samples.")
    parser.add_argument("--dataset", default="london_smart_meters_train",
                        help="Name of <dataset>.npz inside --data_dir.")
    parser.add_argument("--data_dir", default=paths.DATASETS_DIR,
                        help="Folder holding the .npz file (default: timeVAE-pytorch/data).")
    parser.add_argument("--epochs", type=int, default=2000)
    args = parser.parse_args()

    run_vae_pipeline(args.dataset, args.data_dir, args.epochs)
