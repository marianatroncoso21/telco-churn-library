""" Models for the Library

To add a new model, create a child class of SklearnModel and set estimator_class,
 default_params and param_grid.
 """

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from telco_churn_library.base import BaseModel


class SklearnModel(BaseModel):
    """Common code for each model that wraps a scikit-learn classifier."""


    estimator_class = None
    default_params: dict = {}
    param_grid: dict = {}


    def __init__(self, **params):
        if self.estimator_class is None:
            raise TypeError("Child classes must define 'estimator_class'")
        self.params = {**self.default_params, **params}
        self._estimator = self.estimator_class(**self.params)
        self._is_fitted = False


    @property
    def name(self) -> str:
        return type(self).__name__


    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SklearnModel":
        self._estimator.fit(X, y)
        self._is_fitted = True
        return self


    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_is_fitted()
        return self._estimator.predict(X)


    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Prob. of the positive class (churn = 1)"""
        self._check_is_fitted()
        return self._estimator.predict_proba(X)[:, 1]


    def get_estimator(self):
        """An unfitted copy of the scikit-learn estimator (used for tuning)."""
        return self.estimator_class(**self.params)


    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before predicting")



class LogisticRegressionModel(SklearnModel):
    estimator_class = LogisticRegression
    default_params = {"max_iter": 2000, "class_weight": "balanced"}
    param_grid = {"alpha": [0.1, 1.0, 10.0, 100.0]}


class RandomForestModel(SklearnModel):
    estimator_class = RandomForestClassifier
    default_params = {"random_state": 42, "class_weight": "balanced", "n_jobs": -1}
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 5],
    }


class GradientBoostingModel(SklearnModel):
    estimator_class = GradientBoostingClassifier
    default_params = {"random_state": 42}
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
    }