"""Default locations, all relative to the repository root."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "lcl"                      # London Datastore download, unzipped
HOURLY_CSV = DATA_DIR / "interim" / "lcl_hourly.csv"      # output of make_hourly_lcl
PREPARED_DIR = DATA_DIR / "prepared"
DATASET_KEY = "london_smart_meters"
DATASET_DIR = PREPARED_DIR / DATASET_KEY                  # output of prepare_windows

MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

# Synthetic windows written by the three generators (see README, "Train the generators")
DIFFUSIONTS_FAKE = MODELS_DIR / "Diffusion-TS" / "OUTPUT" / "lcl" / "ddpm_fake_lcl.npy"
MCTIMEGAN_FAKE = MODELS_DIR / "MC-TimeGAN" / "helper" / "synthetic_data" / "london_smart_meters_fake.csv"
TIMEVAE_FAKE = (
    MODELS_DIR / "timeVAE-pytorch" / "outputs" / "gen_data" / "london_smart_meters_train"
    / "timeVAE_london_smart_meters_train_prior_samples_6112.npz"  # topped up by src/sample_more.py
)
