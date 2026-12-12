from abc import ABCMeta, abstractmethod

import pandas as pd


class BaseTransformer(metaclass=ABCMeta):
    """Molde for every preprocessor and feature: must implement fit and transform."""

    @abstractmethod
    def fit(self, df: pd.DataFrame):
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        pass


class BaseModel(metaclass=ABCMeta):
    """Molde for every model: must implement fit and predict."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series):
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame):
        pass