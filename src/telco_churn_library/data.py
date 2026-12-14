"""Loading raw data and splitting it for train and test sets"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "Churn"


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the raw TELCO churn CSV into DataFrame"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path)


def split_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features (X) from target (y), converting Yes/No to 1/0."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in the data")
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError(f"'{TARGET_COLUMN}' must only contain 'Yes' or 'No'")
    return X, y.astype(int)


def split_train_test(X, y, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split, so both sets keep the same share of churners"""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
