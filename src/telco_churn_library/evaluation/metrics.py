"""Metrics to evaluate the model.

To add a metric, create a child class of BaseMetric with a name and a compute() method.
Set uses_proba = True if it needs probabilities."""

from abc import ABCMeta, abstractmethod

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class BaseMetric(metaclass=ABCMeta):
    name: str = ""
    uses_proba: bool = False

    @abstractmethod
    def compute(self, y_true: np.ndarray, y_score: np.ndarray) -> float:
        """y_score is the predicted label, or the probability if uses_proba is True."""


class Accuracy(BaseMetric):
    name = "accuracy"

    def compute(self, y_true, y_score):
        return float(accuracy_score(y_true, y_score))


class Recall(BaseMetric):
    name = "recall"

    def compute(self, y_true, y_score):
        return float(recall_score(y_true, y_score, zero_division=0))


class Precision(BaseMetric):
    name = "precision"

    def compute(self, y_true, y_score):
        return float(precision_score(y_true, y_score, zero_division=0))


class F1(BaseMetric):
    name = "f1"

    def compute(self, y_true, y_score):
        return float(f1_score(y_true, y_score, zero_division=0))


class RocAuc(BaseMetric):
    name = "roc_auc"
    uses_proba = True

    def compute(self, y_true, y_score):
        return float(roc_auc_score(y_true, y_score))


DEFAULT_METRICS = [Accuracy(), Precision(), Recall(), F1(), RocAuc()]
