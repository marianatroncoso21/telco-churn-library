"""End-to-end pipeline: raw DataFrame -> preprocessors and features -> model.

The whole ChurnPipeline object (fitted steps + fitted model) is what we save
after training and what the API loads to make predictions, so it can be used 
when a datapoint goes through exactly the same steps as the training data."""

import numpy as np
import pandas as pd

from telco_churn_library.base import BaseModel, BaseTransformer


class ChurnPipeline:
    def __init__(self, steps: list[BaseTransformer], model: BaseModel | None = None):
        self.steps = steps
        self.model = model


    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit every step in order and return the transformed data."""
        for step in self.steps:
            step.fit(X)
            X = step.transform(X)
        return X


    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the already fitted steps in order."""
        for step in self.steps:
            X = step.transform(X)
        return X


    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChurnPipeline":
        if self.model is None:
            raise ValueError("A model is needed to fit the pipeline")
        X_transformed = self.fit_transform(X)
        self.model.fit(X_transformed, y)
        return self


    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._fitted_model().predict(self.transform(X))


    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._fitted_model().predict_proba(self.transform(X))


    def _fitted_model(self) -> BaseModel:
        if self.model is None:
            raise ValueError("The pipeline has no model")
        return self.model