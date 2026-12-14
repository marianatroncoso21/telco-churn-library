# telco-churn-library

Final project for Computing for Data Science (BSE). A small Python library to
predict which customers of a telecom company are going to leave (churn).

The code is split into small pieces (preprocessors, features, models, metrics)
and every piece follows a base class. To add a new piece you only write the
class and add it to one list: `make_steps()` for preprocessors and features,
`CANDIDATE_MODELS` for models and `DEFAULT_METRICS` for metrics.

## Dataset

We use the [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset (IBM sample data, downloaded from Kaggle). It is saved in
`data/telco_churn.csv`.

- 7,043 customers and 21 columns (contract, services, charges, etc.).
- Target: `Churn` (Yes/No). About 26.5% of the customers churned, so the classes
  are imbalanced.
- `TotalCharges` (total amount charged to the customer, roughly
  `MonthlyCharges` × `tenure`) is stored as text, because 11 customers have a
  blank value. All of them have `tenure` = 0 (new customers that have not been
  charged anything yet), so we convert the column to numbers and fill those
  blanks with 0 (`NumericConverter`).

## Project structure

```
telco-churn-library/
├── data/telco_churn.csv          raw dataset
├── src/telco_churn_library/      the library
│   ├── base.py                   base classes BaseTransformer and BaseModel
│   ├── data.py                   load the CSV, split X / y, train / test split
│   ├── preprocessing/preprocessors.py
│   ├── features/features.py
│   ├── steps.py                  list of preprocessors and features, in order
│   ├── pipeline.py               ChurnPipeline: steps + model
│   ├── models/sklearn_models.py
│   ├── models/tuning.py          hyperparameter tuning with cross-validation
│   ├── evaluation/metrics.py
│   └── evaluation/evaluator.py   computes all the metrics at once
├── scripts/train.py              trains, evaluates and saves the model
├── api/main.py                   FastAPI app
├── tests/                        unit tests
└── pyproject.toml
```

The `models/` folder (trained model) is created when you run `scripts/train.py`.
It is in `.gitignore`, so it is not in GitHub.

## How the pipeline works

```
CSV -> split_target -> train / test split -> preprocessors and features -> model -> metrics
```

1. `load_data` reads the CSV and `split_target` separates `X` from `y`
   (`Churn` Yes/No becomes 1/0). Both are functions in `data.py`.
2. `split_train_test` (also a function in `data.py`) makes a stratified 80/20
   split, so both sets keep the same share of churners (about 26.5%).
3. The preprocessors and features are classes that inherit from
   `BaseTransformer`. `make_steps()` (a function in `steps.py`) creates them in
   this order:

   | # | Step | What it does |
   |---|---|---|
   | 1 | `ColumnDropper` | drops `customerID` (it only identifies the customer) |
   | 2 | `NumericConverter` | converts `TotalCharges` to numbers, blanks become 0 (those customers have `tenure` = 0, so they have not been charged anything yet) |
   | 3 | `CategoryFlag` | `long_contract`: 1 if the contract is for one or two years |
   | 4 | `CategoryFlag` | `automatic_payment`: 1 if the customer pays by bank transfer or credit card |
   | 5 | `HasFamily` | `has_family`: 1 if the customer has a partner or dependents |
   | 6 | `NewCustomer` | `new_customer`: 1 if `tenure` is less than 12 months |
   | 7 | `ServiceCounter` | `n_services`: how many of the 8 service columns (phone, multiple lines, online security, online backup, device protection, tech support, streaming TV, streaming movies) are "Yes" |
   | 8 | `DummyEncoder` | one 0/1 column per category, and drops the original text column |
   | 9 | `Scaler` | scales `tenure`, `MonthlyCharges` and `TotalCharges` |

   The features go before `DummyEncoder` and `Scaler` because they need the
   original columns (for example `Contract` as text and `tenure` in months).

4. We try three models: `LogisticRegressionModel`, `RandomForestModel` and
   `GradientBoostingModel` (`models/sklearn_models.py`). Each one is tuned with
   5-fold stratified cross-validation, using F1 as the score, and the model with
   the best F1 is chosen. The preprocessors and features are fitted inside every
   fold, only with the training part of that fold, so there is no data leakage.
5. The chosen model is evaluated once on the test set with accuracy, precision,
   recall, F1 and ROC AUC, and saved. F1 is used to choose the model. The other
   metrics describe it from different angles: how many churners it finds
   (recall), how many of its alarms are right (precision) and how well it ranks
   customers by risk (ROC AUC).

### Why F1

Only 26.5% of the customers churn (1,869 of 7,043), so 73.5% stay (5,174). A
model that says "no churn" for everybody would be right with all the customers
that stay, so it would already have 73.5% accuracy, but it would not find a
single churner. F1 combines precision and recall of the churn class, so it only
goes up if the model actually finds the customers that leave. For the same reason
`LogisticRegressionModel` and `RandomForestModel` use
`class_weight="balanced"`, which gives more weight to the churners during
training.

### Hyperparameters tried

Each model has its grid in `param_grid` (`models/sklearn_models.py`). The tuner
tries every combination:

| Model | Hyperparameters |
|---|---|
| LogisticRegressionModel | `alpha`: 0.1, 1, 10, 100 |
| RandomForestModel | `n_estimators`: 200, 400; `max_depth`: 5, 10, None; `min_samples_leaf`: 1, 5 |
| GradientBoostingModel | `n_estimators`: 100, 200; `learning_rate`: 0.05, 0.1; `max_depth`: 2, 3 |

### Why `fit` and `transform` are separated

Some steps learn something from the data: `DummyEncoder` learns the categories
and `Scaler` learns the mean and standard deviation. They learn it in `fit`,
using only the training data. Then `transform` applies those same values to the
training and the test data.

This way the test data does not influence the model. It also makes sure the
test data ends up with the same columns as the training data.

## Installation

You need [uv](https://docs.astral.sh/uv/) installed. The project uses
Python 3.14 or newer (uv downloads it if you do not have it). From the root of
the repository:

```
uv sync
```

This creates the virtual environment and installs the library and its
dependencies. All the commands below are run from the root of the repository.

## How to use it

### Run the tests

```
uv run pytest
```

With coverage:

```
uv run pytest --cov=telco_churn_library
```

The API tests that make predictions are skipped if the model has not been
trained yet.

### Train the model

```
uv run python scripts/train.py
```

It takes around 1-2 minutes. It prints the cross-validation F1 of each model and
the test metrics, and saves:

- `models/churn_pipeline.joblib`: the fitted pipeline (steps + chosen model)
- `models/metrics.json`: the chosen model, its parameters and its metrics

### Run the API

After training:

```
uv run uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/docs, choose `POST /predict`, click
"Try it out" and "Execute". The API receives one customer as JSON, with the
same columns as the dataset and without `Churn` (`customerID` is optional).
The docs page already has this example filled in (the first customer of the
dataset):

```json
{
  "customerID": "7590-VHVEG",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "No",
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": "29.85"
}
```

And returns:

```json
{
  "churn": true,
  "churn_probability": 0.7221
}
```

`churn_probability` is the probability that the customer leaves, and `churn` is
`true` when that probability is higher than 0.5. If a value is not valid (for
example `"Contract": "Weekly"`), the API returns an error 422 saying which
field is wrong.

There is also `GET /health` to check that the API is running and that the model
file exists.

### Use it in a notebook

From a notebook in the root of the repository:

```python
from telco_churn_library.data import load_data, split_target, split_train_test
from telco_churn_library.models.sklearn_models import RandomForestModel
from telco_churn_library.pipeline import ChurnPipeline
from telco_churn_library.steps import make_steps

df = load_data("data/telco_churn.csv")
X, y = split_target(df)
X_train, X_test, y_train, y_test = split_train_test(X, y)

pipeline = ChurnPipeline(steps=make_steps(), model=RandomForestModel())
pipeline.fit(X_train, y_train)
probabilities = pipeline.predict_proba(X_test)
```

## Results

The split, the cross-validation folds, Random Forest and Gradient Boosting use
`random_state=42` (Logistic Regression always gives the same result), so running
`scripts/train.py` again on the same computer gives the same numbers (other
computers can give slightly different numbers).

Cross-validation F1 of each model (with its best hyperparameters):

| Model | CV F1 |
|---|---|
| LogisticRegressionModel | 0.631 |
| RandomForestModel | 0.635 |
| GradientBoostingModel | 0.590 |

The chosen model was RandomForestModel with `n_estimators=200`,
`max_depth=10` and `min_samples_leaf=5`. Results on the test set (1,409
customers, not used for training or tuning):

| accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|
| 0.757 | 0.529 | 0.789 | 0.633 | 0.841 |

The model finds 79% of the customers that actually churn (recall). Of the
customers it marks as churn, 53% really leave (precision).

The accuracy (75.7%) is only a bit higher than the 73.5% of saying "no churn"
to everybody. This is expected: because of `class_weight="balanced"`, the model
prefers to catch more churners, even if it also marks some customers that
stay. We assume that, for the company, missing a customer that leaves is worse
than contacting one that would have stayed.

## How to extend the library

### Add a preprocessor or a feature

1. Create a class that inherits from `BaseTransformer` (`base.py`) in
   `preprocessing/preprocessors.py` or `features/features.py`.
2. Implement `fit(df)` (leave it with `pass` if it does not need to learn
   anything) and `transform(df)`, which must return a new DataFrame.
3. Pass the columns and options in the constructor (`__init__`) instead of
   writing them inside the code, so the class can be reused.
4. Raise an exception if something is wrong (for example `transform` before
   `fit`, or an empty DataFrame in `fit`).
5. Add it to the list in `make_steps()` (`steps.py`). Features go before
   `DummyEncoder` and `Scaler`.
6. Add tests in `tests/test_preprocessors.py` or `tests/test_features.py`:
   - one test with a small DataFrame written by hand, checking that the output
     has the exact expected values;
   - one test for each edge case (for example an empty DataFrame, or `transform`
     before `fit`), checking that the class raises the right error or still
     returns the right result.

For example (this class is not in the library):

```python
import pandas as pd

from telco_churn_library.base import BaseTransformer


class SeniorAlone(BaseTransformer):
    """Creates a 0/1 column: 1 if the customer is a senior citizen without a partner."""

    def __init__(self, new_column: str = "senior_alone"):
        self.new_column = new_column

    def fit(self, df: pd.DataFrame):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_df = df.copy()
        is_senior = new_df["SeniorCitizen"] == 1
        no_partner = new_df["Partner"] == "No"
        is_senior_alone = is_senior & no_partner
        new_df[self.new_column] = is_senior_alone.astype(int)
        return new_df
```

### Add a model

1. In `models/sklearn_models.py`, create a child class of `SklearnModel` and set
   `estimator_class`, `default_params` and `param_grid` (the hyperparameters to
   try in the tuning).
2. Add it to `CANDIDATE_MODELS` in `scripts/train.py`.
3. If the model does not come from scikit-learn, inherit from `BaseModel`,
   implement `fit`, `predict` and `predict_proba`, and also give it a `name`, a
   `param_grid` and a `params` dictionary, and accept its hyperparameters in the
   constructor, because the tuner uses them.

For example (this class is not in the library):

```python
from sklearn.neighbors import KNeighborsClassifier

from telco_churn_library.models.sklearn_models import SklearnModel


class KNNModel(SklearnModel):
    estimator_class = KNeighborsClassifier
    default_params = {}
    param_grid = {"n_neighbors": [5, 15, 30]}
```

### Add a metric

1. In `evaluation/metrics.py`, create a child class of `BaseMetric` with a
   `name` and a `compute(y_true, y_score)` method.
2. Set `uses_proba = True` if it needs probabilities instead of labels.
3. Add it to `DEFAULT_METRICS`.

For example (this class is not in the library):

```python
from sklearn.metrics import balanced_accuracy_score

from telco_churn_library.evaluation.metrics import BaseMetric


class BalancedAccuracy(BaseMetric):
    name = "balanced_accuracy"

    def compute(self, y_true, y_score):
        return float(balanced_accuracy_score(y_true, y_score))
```

## Team

- Mariana Troncoso ([@marianatroncoso21](https://github.com/marianatroncoso21)):
  dataset, folder structure, base classes, preprocessors, features and their
  tests, integration.
- José Luis Fernández ([@jlfernandezhuaita](https://github.com/jlfernandezhuaita)):
  data split, models, hyperparameter tuning, metrics, training script, API and
  their tests.
