"""TEMPORARY steps so Part B can run end to end before Part A is ready.

Replace these with the real preprocessors and features from 
telco_churn_library.preprocessing and telco_churn_library.features,
then delete the file"""


import pandas as pd

from telco_churn_library.base import BaseTransformer


class PlaceholderPreprocessor(BaseTransformer):
    """Drops the ID, fixes TotalCharges, scales the numbers and one-hot encodes"""

    NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


    def __init__(self):
        self._median_total_charges = None
        self._means = None
        self._stds = None
        self._columns = None

    
    def fit(self, df: pd.DataFrame):
        clean = self._clean(df)
        self._median_total_charges = clean["TotalCharges"].median()
        clean["TotalCharges"] = clean["TotalCharges"].fillna(self._median_total_charges)
        self._means = clean[self.NUMERIC].mean()
        self._stds = clean[self.NUMERIC].std()
        self._columns = self._encode(clean).columns
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        clean = self._clean(df)
        clean["TotalCharges"] = clean["TotalCharges"].fillna(self._median_total_charges)
        clean[self.NUMERIC] = (clean[self.NUMERIC] - self._means) / self._stds
        encoded = self._encode(clean) 
        return encoded.reindex(columns=self._columns, fill_value=0)


    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        clean = df.drop(columns=["customerID"], errors="ignore").copy()
        clean["TotalCharges"] = pd.to_numeric(clean["TotalCharges"], errors="coerce")
        return clean


    @staticmethod
    def _encode(df: pd.DataFrame) -> pd.DataFrame:
        categorical = df.select_dtypes(exclude="number").columns
        return pd.get_dummies(df, columns=categorical, dtype=int)


def make_placeholder_steps() -> list[BaseTransformer]:
    return [PlaceholderPreprocessor()]