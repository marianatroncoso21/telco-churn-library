"""Preprocessors and features for the Telco data, in the order they are applied."""

from telco_churn_library.base import BaseTransformer
from telco_churn_library.features.features import (
    CategoryFlag,
    HasFamily,
    NewCustomer,
    ServiceCounter,
)
from telco_churn_library.preprocessing.preprocessors import (
    ColumnDropper,
    DummyEncoder,
    NumericConverter,
    Scaler,
)

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

TEXT_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def make_steps() -> list[BaseTransformer]:
    """Features go before DummyEncoder and Scaler because they need the original columns."""
    steps = [
        ColumnDropper(columns=["customerID"]),
        NumericConverter(columns=["TotalCharges"]),
        CategoryFlag(
            column="Contract",
            values=["One year", "Two year"],
            new_column="long_contract",
        ),
        CategoryFlag(
            column="PaymentMethod",
            values=["Bank transfer (automatic)", "Credit card (automatic)"],
            new_column="automatic_payment",
        ),
        HasFamily(),
        NewCustomer(),
        ServiceCounter(columns=SERVICE_COLUMNS),
        DummyEncoder(columns=TEXT_COLUMNS),
        Scaler(columns=NUMERIC_COLUMNS),
    ]
    return steps