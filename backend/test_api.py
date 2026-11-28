"""Basic validation and prediction checks for the churn API."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from main import app  # noqa: E402

client = TestClient(app)

SAMPLE = {
    "tenure": 12,
    "Contract": "Month-to-month",
    "MonthlyCharges": 85.5,
    "InternetService": "Fiber optic",
    "TechSupport": "No",
    "PaymentMethod": "Electronic check",
    "MultipleLines": "Yes",
}


def test_health_and_model_metadata():
    assert client.get("/").json()["input_count"] == 7
    info = client.get("/model-info").json()
    assert info["best_model"]
    assert info["test_rows"] > 0


def test_prediction_returns_probability_and_risk():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert isinstance(body["will_churn"], bool)


def test_seven_inputs_affect_prediction():
    base = client.post("/predict", json=SAMPLE).json()["churn_probability"]
    variants = [
        {**SAMPLE, "tenure": 60},
        {**SAMPLE, "Contract": "Two year"},
        {**SAMPLE, "MonthlyCharges": 30.0},
        {**SAMPLE, "InternetService": "DSL"},
        {**SAMPLE, "TechSupport": "Yes"},
        {**SAMPLE, "PaymentMethod": "Credit card (automatic)"},
        {**SAMPLE, "MultipleLines": "No"},
    ]
    probabilities = [client.post("/predict", json=row).json()["churn_probability"] for row in variants]
    assert any(value != base for value in probabilities)


def test_monthly_charge_estimate_changes_smoothly_for_fixed_profile():
    profile = {**SAMPLE, "PaymentMethod": "Mailed check", "MultipleLines": "No"}
    estimates = []
    for charge in (70, 100, 150):
        response = client.post("/predict", json={**profile, "MonthlyCharges": charge})
        assert response.status_code == 200
        estimates.append(response.json()["churn_probability"])
    assert max(abs(right - left) for left, right in zip(estimates, estimates[1:])) < 0.10


def test_invalid_categories_and_inconsistent_service_are_rejected():
    assert client.post("/predict", json={**SAMPLE, "Contract": "Flexible"}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "InternetService": "No"}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "PaymentMethod": "Cash"}).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "MonthlyCharges": 0}).status_code == 422


def test_missing_field_and_out_of_range_are_rejected():
    missing = {key: value for key, value in SAMPLE.items() if key != "tenure"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**SAMPLE, "tenure": 100}).status_code == 422
