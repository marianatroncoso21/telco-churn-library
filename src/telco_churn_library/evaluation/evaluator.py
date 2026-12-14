"""Computes a set of metrics for a fitted model or pipeline."""

import pandas as pd

from telco_churn_library.evaluation.metrics import DEFAULT_METRICS, BaseMetric


class Evaluator:
    def __init__(self, metrics: list[BaseMetric] | None = None):
        self.metrics = metrics if metrics is not None else DEFAULT_METRICS


    def evaluate(self, predictor, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """predictor is anything with predict() and predict_proba() methods"""
        y_pred = predictor.predict(X)
        needs_proba = any(metric.uses_proba for metric in self.metrics)
        y_proba = predictor.predict_proba(X) if needs_proba else None

        return {
            metric.name: metric.compute(y, y_proba if metric.uses_proba else y_pred)
            for metric in self.metrics
        }