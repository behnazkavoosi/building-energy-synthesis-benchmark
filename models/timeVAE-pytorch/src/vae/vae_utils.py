import random
import torch
import numpy as np

from vae.timevae import TimeVAE


def set_seeds(seed: int = 111) -> None:
    """
    Set seeds for reproducibility.

    Args:
        seed (int): The seed value to set.
    """
    # Set the seed for PyTorch
    torch.manual_seed(seed)

    # Set the seed for NumPy
    np.random.seed(seed)

    # Set the seed for Python built-in random module
    random.seed(seed)


def instantiate_vae_model(
    vae_type: str, sequence_length: int, feature_dim: int, batch_size: int, **kwargs
) -> TimeVAE:
    """Instantiate a TimeVAE model (the only VAE type kept in this repository)."""
    set_seeds(seed=123)
    if vae_type != "timeVAE":
        raise ValueError(f"Unrecognized model type [{vae_type}]; only timeVAE is included.")
    return TimeVAE(seq_len=sequence_length, feat_dim=feature_dim, batch_size=batch_size, **kwargs)


def train_vae(vae, train_data, max_epochs, verbose=0):
    """
    Train a VAE model.

    Args:
        vae (TimeVAE): The VAE model to train.
        train_data (np.ndarray): The training data which must be of shape
                                 [num_samples, window_len, feature_dim].
        max_epochs (int, optional): The maximum number of epochs to train
                                    the model.
                                    Defaults to 100.
        verbose (int, optional): Verbose arg for keras model.fit()
    """
    vae.fit_on_data(train_data, max_epochs, verbose)


def save_vae_model(vae, dir_path: str) -> None:
    """
    Save the weights of a VAE model.

    Args:
        vae (TimeVAE): The VAE model to save.
        dir_path (str): The directory to save the model weights.
    """
    vae.save(dir_path)


def get_prior_samples(vae, num_samples: int):
    """
    Get prior samples from the VAE model.

    Args:
        vae (TimeVAE): The trained VAE model.
        num_samples (int): The number of samples to generate.

    Returns:
        np.ndarray: The prior samples.
    """
    return vae.get_prior_samples(num_samples=num_samples)
