"""Load and clean data."""

import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split

from ml_practice.utils import RAW_DIR

_TOY_DATASETS = {
    "iris": datasets.load_iris,
    "wine": datasets.load_wine,
    "breast_cancer": datasets.load_breast_cancer,
}


def load_toy(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a built-in sklearn dataset as (X, y)."""
    if name not in _TOY_DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(_TOY_DATASETS)}")
    bunch = _TOY_DATASETS[name](as_frame=True)
    return bunch.data, bunch.target


def load_csv(filename: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV from data/raw and split off the target column."""
    df = pd.read_csv(RAW_DIR / filename)
    return df.drop(columns=[target]), df[target]


def split(X, y, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
