import pandas as pd

from telco_churn_library.base import BaseTransformer


class ColumnDropper(BaseTransformer):
    """Drops columns that are not useful to predict (e.g. customerID)."""

    def __init__(self, columns: list):
        self.columns = columns

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.drop(columns=self.columns)
        return new_df


class NumericConverter(BaseTransformer):
    """Converts text columns to numbers and fills the values that cannot be converted."""

    def __init__(self, columns: list, fill_value: float = 0):
        self.columns = columns
        self.fill_value = fill_value

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        for column in self.columns:
            numeric_column = pd.to_numeric(new_df[column], errors="coerce")
            new_df[column] = numeric_column.fillna(self.fill_value)
        return new_df


def encode_target(df: pd.DataFrame, column: str = "Churn") -> pd.DataFrame:
    """Converts the target column from Yes/No to 1/0."""
    new_df = df.copy()
    encoded = new_df[column].map({"Yes": 1, "No": 0})
    if encoded.isna().any():
        raise ValueError(f"Column {column} must only contain 'Yes' or 'No'")
    new_df[column] = encoded
    return new_df


class DummyEncoder(BaseTransformer):
    """Creates one 0/1 column per category learned in fit and drops the original column."""

    def __init__(self, columns: list):
        self.columns = columns
        self.categories = {}

    def fit(self, df: pd.DataFrame):
        if df.empty:
            raise ValueError("Cannot fit on an empty DataFrame")
        for column in self.columns:
            self.categories[column] = df[column].unique()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.categories:
            raise ValueError("DummyEncoder must be fitted before transform")
        new_df = df.copy()
        for column in self.columns:
            for category in self.categories[column]:
                new_column = f"{column}_{category}"
                is_category = new_df[column] == category
                new_df[new_column] = is_category.astype(int)
        new_df = new_df.drop(columns=self.columns)
        return new_df


class Scaler(BaseTransformer):
    """Scales numeric columns with the mean and standard deviation learned in fit."""

    def __init__(self, columns: list):
        self.columns = columns
        self.means = {}
        self.stds = {}

    def fit(self, df: pd.DataFrame):
        if df.empty:
            raise ValueError("Cannot fit on an empty DataFrame")
        for column in self.columns:
            self.means[column] = df[column].mean()
            self.stds[column] = df[column].std()
            if self.stds[column] == 0:
                raise ValueError(
                    f"Column {column} has standard deviation 0 and cannot be scaled"
                )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.means:
            raise ValueError("Scaler must be fitted before transform")
        new_df = df.copy()
        for column in self.columns:
            centered = new_df[column] - self.means[column]
            new_df[column] = centered / self.stds[column]
        return new_df
