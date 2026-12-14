"""Tests for the API. They need the model trained by scripts/train.py."""

import pytest
from fastapi.testclient import TestClient

from api.main import MODEL_PATH, app

client = TestClient(app)

CUSTOMER = {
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


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run scripts/train.py first")


def test_health():
    assert client.get("/health").status_code == 200


@needs_model
def test_predict_returns_probability():
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["churn"], bool)


@needs_model
@pytest.mark.parametrize(
    "payment",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
def test_predict_accepts_every_payment_method(payment):
    response = client.post("/predict", json={**CUSTOMER, "PaymentMethod": payment})
    assert response.status_code == 200


@needs_model
def test_predict_accepts_blank_total_charges():
    response = client.post("/predict", json={**CUSTOMER, "tenure": 0, "TotalCharges": " "})
    assert response.status_code == 200


def test_predict_rejects_invalid_values():
    response = client.post("/predict", json={**CUSTOMER, "Contract": "Ten years"})
    assert response.status_code == 422