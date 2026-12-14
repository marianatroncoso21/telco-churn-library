"""Tests for Part B: data, models, tuning, metrics and pipeline."""

import numpy as np
import pandas as pd
import pytest

from telco_churn_library.base import BaseTransformer
from telco_churn_library.data import split_target
from telco_churn_library.evaluation.evaluator import Evaluator
from telco_churn_library.evaluation.metrics import F1, Accuracy, Recall, RocAuc
from telco_churn_library.models.sklearn_models import (
    LogisticRegressionModel,
    RandomForestModel,
)
from telco_churn_library.models.tuning import HyperparameterTuner
from telco_churn_library.pipeline import ChurnPipeline


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    y = pd.Series((X["a"] > 0).astype(int))
    return X, y


class AddOne(BaseTransformer):
    def fit(self, df):
        return self

    def transform(self, df):
        return df + 1


def test_split_target_converts_yes_no():
    df = pd.DataFrame({"x": [1, 2], "Churn": ["Yes", "No"]})
    X, y = split_target(df)
    assert list(X.columns) == ["x"]
    assert y.tolist() == [1, 0]


def test_split_target_rejects_unknown_values():
    df = pd.DataFrame({"x": [1], "Churn": ["Maybe"]})
    with pytest.raises(ValueError):
        split_target(df)


def test_model_predicts_after_fit(toy_data):
    X, y = toy_data
    model = LogisticRegressionModel().fit(X, y)
    assert model.predict(X).shape == (100,)
    proba = model.predict_proba(X)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_fails_before_fit(toy_data):
    X, _ = toy_data
    with pytest.raises(RuntimeError):
        RandomForestModel().predict(X)


def test_model_params_override_defaults():
    model = RandomForestModel(n_estimators=10)
    assert model.params["n_estimators"] == 10
    assert model.params["random_state"] == 42


def test_tuner_returns_fitted_model_with_params_from_grid(toy_data):
    X, y = toy_data
    result = HyperparameterTuner(cv=3).tune(LogisticRegressionModel(), [AddOne()], X, y)
    assert result.best_params["alpha"] in LogisticRegressionModel.param_grid["alpha"]
    assert result.pipeline.predict(X).shape == (100,)


def test_metrics_on_known_values():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0])
    assert Accuracy().compute(y_true, y_pred) == 0.75
    assert Recall().compute(y_true, y_pred) == 0.5
    assert F1().compute(y_true, y_pred) == pytest.approx(2 / 3)
    assert RocAuc().compute(y_true, np.array([0.9, 0.1, 0.8, 0.2])) == 1.0


def test_evaluator_returns_every_metric(toy_data):
    X, y = toy_data
    model = LogisticRegressionModel().fit(X, y)
    result = Evaluator().evaluate(model, X, y)
    assert set(result) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_pipeline_applies_steps_before_model(toy_data):
    X, y = toy_data
    pipeline = ChurnPipeline(steps=[AddOne()], model=LogisticRegressionModel())
    pipeline.fit(X, y)
    pd.testing.assert_frame_equal(pipeline.transform(X), X + 1)
    assert pipeline.predict(X).shape == (100,)
