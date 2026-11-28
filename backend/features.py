"""Five raw inputs shared by training, inference, and the web form."""

INPUT_FIELDS = (
    "tenure",
    "Contract",
    "MonthlyCharges",
    "InternetService",
    "TechSupport",
)

NUMERIC_FIELDS = ("tenure", "MonthlyCharges")
CATEGORICAL_FIELDS = ("Contract", "InternetService", "TechSupport")


def select_inputs(row: dict) -> dict:
    """Return the model's five inputs in the expected, stable order."""
    return {field: row[field] for field in INPUT_FIELDS}
