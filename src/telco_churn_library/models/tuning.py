"""Hyperparameter tuning with cross-validation.

The preprocessors and features are fitted inside every fold, using only the
training part of that fold, so the validation part never leaks into them."""

import copy
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from telco_churn_library.base import BaseTransformer
from telco_churn_library.evaluation.metrics import F1, BaseMetric
from telco_churn_library.models.sklearn_models import SklearnModel
from telco_churn_library.pipeline import ChurnPipeline


@dataclass
class TuningResult:
    pipeline: ChurnPipeline
    best_params: dict
    best_score: float


class HyperparameterTuner:
    """Tries every combination of the model's param_grid and keeps the best one.

    Each combination is scored with stratified k-fold cross-validation on the
    training data only, so the test set is never used to choose parameters."""

    def __init__(
        self, metric: BaseMetric | None = None, cv: int = 5, random_state: int = 42
    ):
        self.metric = metric if metric is not None else F1()
        self.cv = cv
        self.random_state = random_state

    def tune(
        self,
        model: SklearnModel,
        steps: list[BaseTransformer],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> TuningResult:
        best_params = None
        best_score = -1.0
        for params in ParameterGrid(model.param_grid):
            score = self._cross_validate(model, params, steps, X, y)
            if score > best_score:
                best_score = score
                best_params = params

        best_pipeline = self._make_pipeline(model, best_params, steps)
        best_pipeline.fit(X, y)
        return TuningResult(
            pipeline=best_pipeline,
            best_params=best_params,
            best_score=best_score,
        )

    def _cross_validate(self, model, params, steps, X, y) -> float:
        """Average score of one combination of parameters over the folds."""
        folds = StratifiedKFold(
            n_splits=self.cv, shuffle=True, random_state=self.random_state
        )
        scores = []
        for train_index, val_index in folds.split(X, y):
            X_fold_train = X.iloc[train_index]
            y_fold_train = y.iloc[train_index]
            X_fold_val = X.iloc[val_index]
            y_fold_val = y.iloc[val_index]

            pipeline = self._make_pipeline(model, params, steps)
            pipeline.fit(X_fold_train, y_fold_train)
            if self.metric.uses_proba:
                y_score = pipeline.predict_proba(X_fold_val)
            else:
                y_score = pipeline.predict(X_fold_val)
            scores.append(self.metric.compute(y_fold_val, y_score))
        return sum(scores) / len(scores)

    @staticmethod
    def _make_pipeline(model, params, steps) -> ChurnPipeline:
        """New, unfitted copies of the steps and the model, so folds do not share anything."""
        fold_steps = copy.deepcopy(steps)
        fold_model = type(model)(**{**model.params, **params})
        return ChurnPipeline(steps=fold_steps, model=fold_model)
