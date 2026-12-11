import os
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from api.schemas import PredictionResponse, TransactionRequest

app = FastAPI(title="SentinelStream Fraud API", version="1.0.0")

FEATURE_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrg",
    "errorBalanceDest",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

model = None


def load_latest_model():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name("sentinel-stream-fraud-detection")
    if exp is None:
        return None
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    run_id = runs[0].info.run_id
    return mlflow.lightgbm.load_model(f"runs:/{run_id}/model")


@app.on_event("startup")
def startup_event():
    global model
    try:
        model = load_latest_model()
    except Exception as exc:
        print(f"Warning: could not load model from MLflow: {exc}")
        model = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python -m src.train` first.",
        )

    row = tx.model_dump()
    row["errorBalanceOrg"] = row["newbalanceOrig"] + row["amount"] - row["oldbalanceOrg"]
    row["errorBalanceDest"] = row["oldbalanceDest"] + row["amount"] - row["newbalanceDest"]

    df = pd.DataFrame([[row[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    prob = float(model.predict(df)[0])
    pred = int(prob >= 0.5)

    # Lightweight feature contribution proxy via tree feature importances
    importances = model.feature_importance(importance_type="gain")
    total_gain = float(np.sum(importances)) or 1.0
    ranked_idx = np.argsort(importances)[::-1][:3]
    top_factors = [
        {FEATURE_COLUMNS[i]: round(float(importances[i] / total_gain), 4)}
        for i in ranked_idx
    ]

    return PredictionResponse(
        fraud_probability=round(prob, 6),
        is_fraud_pred=pred,
        top_factors=top_factors,
    )
