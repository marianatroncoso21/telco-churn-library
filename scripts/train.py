"""Train the churn model end to end and save it for the API.

Run from the root of the repository:

    uv run python scripts/train.py"""


import json
from pathlib import Path

import joblib

from telco_churn_library.data import load_data, split_target, split_train_test
from telco_churn_library.evaluation.evaluator import Evaluator
from telco_churn_library.models.sklearn_models import (
    GradientBoostingModel,
    LogisticRegressionModel,
    RandomForestModel,
)
from telco_churn_library.models.tuning import HyperparameterTuner
from telco_churn_library.pipeline import ChurnPipeline

# TODO (MARIANA): REEMPLAZAR CON LOS PREPROCESADORES Y FEATURES REALES
from telco_churn_library.placeholder import make_placeholder_steps

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

CANDIDATE_MODELS = [LogisticRegressionModel(),RandomForestModel(), GradientBoostingModel()]


def main() -> None:
    # 1. Load and split
    X, y = split_target(load_data(DATA_PATH))
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # 2. Preprocessing and features (fitted on the training data only)
    pipeline = ChurnPipeline(steps=make_placeholder_steps())
    X_train_transformed = pipeline.fit_transform(X_train)

    # 3. Hyperparameter tuning of every candidate model with cross-validation
    tuner = HyperparameterTuner(scoring="f1", cv=5)
    results = []
    for model in CANDIDATE_MODELS:
        result = tuner.tune(model, X_train_transformed, y_train)
        print(f"{model.name}: CV F1 = {result.best_score:.3f} params = {result.best_params}")
        results.append(result)

    # 4. Keep the best model
    best = max(results, key=lambda result: result.best_score)
    pipeline.model = best.model
    print(f"\nBest Model: {best.model.name}")

    # 5. Evaluate on the test set, never seen during training or tuning
    test_metrics = Evaluator().evaluate(pipeline, X_test, y_test)
    for name, value in test_metrics.items():
        print(f"    {name:>9}: {value:.3f}")

    # 6. Save the fitted pipeline and the metrics
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "model": best.model.name,
                "best_params": best.best_params,
                "cv_f1": best.best_score,
                "test_metrics": test_metrics,
            },
            indent=2,
            default=str
        )
    )
    print(f"\nPipeline saved to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()