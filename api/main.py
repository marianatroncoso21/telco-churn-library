"""API that serves the churn model trained by scripts/train.py.

Run from the root of the repository:

    uv run uvicorn api.main:app --reload

Then open http://127.0.0.1:8000/docs to try it."""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_pipeline.joblib"

YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    """One customer, with the same columns as the dataset (without Churn)."""

    customerID: str | None = None
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0,1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | str 

    model_config = {
        "json_schema_extra": {
            "example": {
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
                "TotalCharges": "29.85",
            }
        }
    }


class Prediction(BaseModel):
    churn: bool
    churn_probability: float


app = FastAPI(title="Telco Churn API", version="0.1.0")
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not found. Run 'uv run python scripts/train.py' first.",
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    pipeline = get_pipeline()
    row = pd.DataFrame([customer.model_dump()])
    probability = float(pipeline.predict_proba(row)[0])
    prediction = int(pipeline.predict(row)[0])
    return Prediction(churn=bool(prediction), churn_probability=round(probability, 4))