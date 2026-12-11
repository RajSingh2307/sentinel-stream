from fastapi.testclient import TestClient
from api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


def test_predict_valid_payload():
    payload = {
        "step": 1,
        "amount": 9839.64,
        "oldbalanceOrg": 170136.0,
        "newbalanceOrig": 160296.36,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "type_PAYMENT": 1,
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["is_fraud_pred"] in (0, 1)
        assert len(body["top_factors"]) == 3


def test_predict_rejects_negative_amount():
    bad_payload = {
        "step": 1,
        "amount": -50.0,
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 150.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422
