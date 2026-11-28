# Telco Customer Churn Prediction

A complete customer churn prediction project adapted from the supplied employee attrition codebase and rebuilt for the Telco Customer Churn dataset. It includes data exploration, model training, a saved scikit-learn pipeline, a FastAPI service, automated checks, and a browser form.

## Inputs

The web form uses seven dataset fields: customer tenure, contract type, monthly charges, internet service, technical support, payment method, and multiple phone lines. Payment method and multiple phone lines were selected after comparing candidate fields with cross-validation on the training data.

The returned probability is a model estimate from historical records. It is not a guarantee, causal explanation, or suitable basis for decisions about real customers.

## Run in VS Code (Windows PowerShell)

Open this repository folder in VS Code. Enter these commands in the integrated terminal, one at a time:

```powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload
```

Keep the terminal running. Open <http://127.0.0.1:8000/app/> for the web form or <http://127.0.0.1:8000/docs> to try the API. Stop the server with Ctrl+C.

The trained model is included, so you do not need the CSV to run predictions.

## Retrain the model

The dataset is not committed. Download/obtain the Telco Customer Churn CSV and pass its location:

```powershell
backend\.venv\Scripts\python.exe backend\train_model.py --data "D:\path\to\WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

Training compares four candidate classifiers with stratified cross-validation, selects by mean F1, then reports metrics on a held-out stratified test set. The full preprocessing pipeline is fitted inside each CV fold to avoid preprocessing leakage. The saved model and `backend/model_info.json` are regenerated.

## Tests

```powershell
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
backend\.venv\Scripts\python.exe -m pytest -q backend
```

## Model evaluation

See `backend/model_info.json` for the measured held-out accuracy, precision, recall, F1, ROC-AUC, test-set size, and confusion matrix. These scores describe only the provided dataset and this fixed split; do not describe them as a guarantee of real-world performance.

## Project layout

```text
backend/   API, model inference, training, tests, trained artifact
frontend/  browser interface
notebook/  dataset exploration and training notes
```

## Resume description

**Telco Customer Churn Prediction | Python, pandas, scikit-learn, FastAPI, HTML/CSS/JavaScript** — Built a full-stack ML application that estimates customer churn probability from seven service and billing inputs. Implemented leakage-safe preprocessing, cross-validated feature/model selection, evaluation on a stratified held-out set, and prediction serving through a validated REST API and interactive web form. Add the actual test metrics from `backend/model_info.json` when describing model performance.
