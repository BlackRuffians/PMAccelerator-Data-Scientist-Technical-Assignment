"""Paths and dataset loading helpers."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Kaggle download name may vary slightly; try these in order.
CANDIDATE_FILENAMES = [
    "Global Weather Repository.csv",
    "global_weather_repository.csv",
    "GlobalWeatherRepository.csv",
]


def find_dataset_path() -> Path:
    for name in CANDIDATE_FILENAMES:
        p = DATA_DIR / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        "No weather CSV found in data/. Download the Kaggle "
        "'World Weather Repository' dataset and place the main CSV in data/. "
        f"Tried: {CANDIDATE_FILENAMES}"
    )


def load_raw() -> pd.DataFrame:
    path = find_dataset_path()
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    return df
