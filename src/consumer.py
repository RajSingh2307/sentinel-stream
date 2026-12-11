import time
import redis
import requests
import psycopg2

API_URL = "http://localhost:8000/predict"
STREAM_NAME = "transactions_stream"


def init_db():
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname="fraud_db",
        user="admin",
        password="password",
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS fraud_predictions (
                id SERIAL PRIMARY KEY,
                stream_id TEXT,
                step INT,
                tx_type TEXT,
                amount FLOAT,
                fraud_probability FLOAT,
                is_fraud_pred INT,
                actual_is_fraud INT,
                latency_ms FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
    return conn


def run_consumer():
    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    conn = init_db()
    last_id = "0-0"

    print("Consumer listening to Redis stream... (Press Ctrl+C to stop)")
    while True:
        messages = r.xread({STREAM_NAME: last_id}, count=10, block=2000)
        if not messages:
            continue

        for _, entries in messages:
            for msg_id, data in entries:
                last_id = msg_id
                tx_type = data["type"]

                payload = {
                    "step": int(data["step"]),
                    "amount": float(data["amount"]),
                    "oldbalanceOrg": float(data["oldbalanceOrg"]),
                    "newbalanceOrig": float(data["newbalanceOrig"]),
                    "oldbalanceDest": float(data["oldbalanceDest"]),
                    "newbalanceDest": float(data["newbalanceDest"]),
                    "type_CASH_OUT": 1 if tx_type == "CASH_OUT" else 0,
                    "type_DEBIT": 1 if tx_type == "DEBIT" else 0,
                    "type_PAYMENT": 1 if tx_type == "PAYMENT" else 0,
                    "type_TRANSFER": 1 if tx_type == "TRANSFER" else 0,
                }

                start = time.perf_counter()
                resp = requests.post(API_URL, json=payload, timeout=5)
                latency_ms = round((time.perf_counter() - start) * 1000, 2)

                if resp.status_code == 200:
                    result = resp.json()
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO fraud_predictions
                            (stream_id, step, tx_type, amount, fraud_probability, is_fraud_pred, actual_is_fraud, latency_ms)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                msg_id,
                                payload["step"],
                                tx_type,
                                payload["amount"],
                                result["fraud_probability"],
                                result["is_fraud_pred"],
                                int(data["actual_is_fraud"]),
                                latency_ms,
                            ),
                        )
                    flag = "🚨 FRAUD" if result["is_fraud_pred"] == 1 else "✅ OK"
                    print(
                        f"{flag} | Prob: {result['fraud_probability']:.4f} | "
                        f"Actual: {data['actual_is_fraud']} | Latency: {latency_ms}ms"
                    )
                else:
                    print(f"API Error {resp.status_code}: {resp.text}")


if __name__ == "__main__":
    run_consumer()
