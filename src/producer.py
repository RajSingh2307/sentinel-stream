import time
import redis
import pandas as pd


def run_producer(num_events: int = 100, delay_sec: float = 0.05):
    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    stream_name = "transactions_stream"

    print(f"Loading sample transactions to stream {num_events} events...")
    df = pd.read_csv("data/transactions.csv", nrows=50000)
    # Grab a mix of normal and fraud transactions so you see alerts in action
    fraud_df = df[df["isFraud"] == 1].head(10)
    normal_df = df[df["isFraud"] == 0].head(num_events - len(fraud_df))
    sample_df = pd.concat([normal_df, fraud_df]).sample(frac=1, random_state=42)

    for idx, row in sample_df.iterrows():
        event = {
            "step": str(int(row["step"])),
            "type": str(row["type"]),
            "amount": str(float(row["amount"])),
            "oldbalanceOrg": str(float(row["oldbalanceOrg"])),
            "newbalanceOrig": str(float(row["newbalanceOrig"])),
            "oldbalanceDest": str(float(row["oldbalanceDest"])),
            "newbalanceDest": str(float(row["newbalanceDest"])),
            "actual_is_fraud": str(int(row["isFraud"])),
        }
        msg_id = r.xadd(stream_name, event)
        print(f"Produced event {msg_id} | Type: {event['type']} | Amount: {event['amount']}")
        time.sleep(delay_sec)

    print("Finished streaming batch.")


if __name__ == "__main__":
    run_producer()
