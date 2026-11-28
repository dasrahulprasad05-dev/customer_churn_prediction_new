"""Train and evaluate the seven-input telecom customer churn model.

Run from the project root:
    python backend/train_model.py --data "D:/path/WA_Fn-UseC_-Telco-Customer-Churn.csv"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL_FIELDS, INPUT_FIELDS, NUMERIC_FIELDS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = Path(__file__).resolve().parent / "churn_model.joblib"
INFO_PATH = Path(__file__).resolve().parent / "model_info.json"
TARGET = "Churn"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    required = set(INPUT_FIELDS) | {TARGET}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    X = data.loc[:, INPUT_FIELDS].copy()
    for column in NUMERIC_FIELDS:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    for column in CATEGORICAL_FIELDS:
        X[column] = X[column].astype("string").str.strip()

    y = data[TARGET].astype("string").str.strip().map({"No": 0, "Yes": 1})
    clean = X.notna().all(axis=1) & y.notna()
    X = X.loc[clean].reset_index(drop=True)
    y = y.loc[clean].astype(int).reset_index(drop=True)
    if not np.isfinite(X.loc[:, NUMERIC_FIELDS].to_numpy(dtype=float)).all():
        raise ValueError("The selected numeric inputs contain non-finite values.")
    if y.nunique() != 2:
        raise ValueError("The dataset must include both Churn=Yes and Churn=No examples.")
    return X, y


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(NUMERIC_FIELDS)),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FIELDS)),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    models = {
        "Logistic Regression": LogisticRegression(
            solver="liblinear", max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=2, random_state=42
        ),
    }
    return {
        name: Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        for name, estimator in models.items()
    }


def train(data_path: Path, model_path: Path = MODEL_PATH) -> dict:
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_candidates = candidates()
    cv_f1: dict[str, float] = {}
    for name, pipeline in model_candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        cv_f1[name] = float(scores.mean())
        print(f"{name}: mean CV F1 = {cv_f1[name]:.4f}")

    best_name = max(cv_f1, key=cv_f1.get)
    best_model = model_candidates[best_name]
    best_model.fit(X_train, y_train)
    classes = list(best_model.classes_)
    if 1 not in classes:
        raise RuntimeError("The trained model is missing the positive Churn=Yes class.")
    probabilities = best_model.predict_proba(X_test)[:, classes.index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "cv_f1": cv_f1[best_name],
    }
    confusion = confusion_matrix(y_test, predictions).tolist()
    package = {
        "model": best_model,
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
        "input_fields": list(INPUT_FIELDS),
        "positive_class": "Yes",
        "decision_threshold": 0.5,
        "test_metrics": metrics,
        "confusion_matrix": confusion,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, model_path)

    info = {
        "best_model": best_name,
        "scikit_learn_version": sklearn.__version__,
        "input_fields": list(INPUT_FIELDS),
        "test_scores": metrics,
        "confusion_matrix": confusion,
        "test_rows": int(len(y_test)),
        "threshold": 0.5,
    }
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"\nSelected: {best_name}")
    print("Held-out metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    print("Confusion matrix (true rows, predicted columns; No, Yes):")
    print(confusion)
    print(classification_report(y_test, predictions, target_names=["No churn", "Churn"], zero_division=0))
    print(f"Saved model: {model_path}")
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the Telco churn CSV")
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Path for churn_model.joblib")
    args = parser.parse_args()
    train(args.data, args.output)
