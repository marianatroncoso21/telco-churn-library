from abc import ABCMeta, abstractmethod

import pandas as pd


class BaseTransformer(metaclass=ABCMeta):
    """Base class for every preprocessor and feature: must implement fit and transform."""

    @abstractmethod
    def fit(self, df: pd.DataFrame):
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        pass


class BaseModel(metaclass=ABCMeta):
    """Base class for every model: must implement fit, predict and predict_proba."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series):
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame):
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame):
        pass
