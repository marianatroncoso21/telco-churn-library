""" Hyperparameters tuning for cross validation"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from telco_churn_library.models.sklearn_models import SklearnModel


@dataclass
class TuningResult:
    model: SklearnModel
    best_params: dict
    best_score: float


class HyperparameterTuner:
    """ Tries every combination of model's param_grid and keeps the best one.

    This is based on the computing with stratified k-fold cross-validation on 
    training data only, so the test set is never used to choose parameters."""


    def __init__(self, scoring: str = "f1", cv: int = 5, random_state: int = 42):
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state


    def tune(self, model: SklearnModel, X: pd.DataFrame, y: pd.Series) -> TuningResult:
        folds = StratifiedKFold(
            n_splits=self.cv, shuffle=True, random_state=self.random_state
        )
        search = GridSearchCV(
            estimator=model.get_estimator(),
            param_grid=model.param_grid,
            scoring=self.scoring,
            cv=folds,
            n_jobs=-1
        )
        search.fit(X, y)


        best_model = type(model)(**{**model.params, **search.best_params_})
        best_model.fit(X, y)
        return TuningResult(
            model=best_model,
            best_params=search.best_params_,
            best_score=float(search.best_score_),
        )