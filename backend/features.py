"""Seven raw inputs shared by training, inference, and the web form."""

INPUT_FIELDS = (
    "tenure",
    "Contract",
    "MonthlyCharges",
    "InternetService",
    "TechSupport",
    "PaymentMethod",
    "MultipleLines",
)

NUMERIC_FIELDS = ("tenure", "MonthlyCharges")
CATEGORICAL_FIELDS = (
    "Contract",
    "InternetService",
    "TechSupport",
    "PaymentMethod",
    "MultipleLines",
)


def select_inputs(row: dict) -> dict:
    """Return the model's seven inputs in the expected, stable order."""
    return {field: row[field] for field in INPUT_FIELDS}

