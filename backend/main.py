"""FastAPI service for the seven-input Telco Customer Churn model."""

import json
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from predictor import package, predict_churn

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).parent
MODEL_INFO_PATH = BASE_DIR / "model_info.json"
model_info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8")) if MODEL_INFO_PATH.exists() else {}

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Estimate customer churn probability from seven customer inputs.",
    version="3.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5500,http://localhost:5500",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Customer(BaseModel):
    tenure: int = Field(ge=0, le=72, description="Months the customer has stayed")
    Contract: Literal["Month-to-month", "One year", "Two year"]
    MonthlyCharges: float = Field(gt=0, le=200, allow_inf_nan=False, description="Monthly bill in USD")
    InternetService: Literal["DSL", "Fiber optic", "No"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MultipleLines: Literal["Yes", "No", "No phone service"]

    @model_validator(mode="after")
    def support_matches_internet_service(self):
        if self.InternetService == "No" and self.TechSupport != "No internet service":
            raise ValueError("Choose 'No internet service' when InternetService is 'No'.")
        if self.InternetService != "No" and self.TechSupport == "No internet service":
            raise ValueError("Choose Yes or No for TechSupport when internet service is available.")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure": 12,
                "Contract": "Month-to-month",
                "MonthlyCharges": 85.5,
                "InternetService": "Fiber optic",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "MultipleLines": "Yes",
            }
        }
    }


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    will_churn: bool
    risk_level: Literal["Low", "Medium", "High"]
    message: str
    warning_flags: list[str]


THRESHOLD = float(package.get("decision_threshold", 0.5))


def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def warning_flags(customer: Customer) -> list[str]:
    """Simple indicators from dataset patterns, not a model explanation."""
    flags = []
    if customer.Contract == "Month-to-month":
        flags.append("Month-to-month contract")
    if customer.tenure < 12:
        flags.append("Customer tenure under 12 months")
    if customer.MonthlyCharges >= 80:
        flags.append("Monthly charges are high")
    if customer.TechSupport == "No":
        flags.append("No technical support")
    if customer.PaymentMethod == "Electronic check":
        flags.append("Electronic check payment method")
    return flags


@app.get("/")
def home():
    return {
        "status": "ok",
        "message": "Customer Churn API is running. Open /docs to try it.",
        "model": package["model_name"],
        "input_count": len(package["input_fields"]),
    }


@app.get("/model-info")
def get_model_info():
    return model_info


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    try:
        probability = predict_churn(customer.model_dump())
    except Exception as error:
        logger.exception("Customer churn prediction failed")
        raise HTTPException(status_code=500, detail="Prediction could not be calculated.") from error

    band = risk_level(probability)
    messages = {
        "High": "The model estimates a higher churn likelihood for this customer.",
        "Medium": "The model estimates a moderate churn likelihood for this customer.",
        "Low": "The model estimates a lower churn likelihood for this customer.",
    }
    return Prediction(
        churn_probability=round(probability, 4),
        will_churn=probability >= THRESHOLD,
        risk_level=band,
        message=messages[band],
        warning_flags=warning_flags(customer),
    )


FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
