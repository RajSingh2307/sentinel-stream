import os
import pandas as pd
import psycopg2
from evidently import Report
from evidently.presets import DataDriftPreset


def generate_drift_report():
    os.makedirs("reports", exist_ok=True)

    # 1. Load reference baseline from training data
    ref_df = pd.read_csv("data/transactions.csv", nrows=5000)[["step", "type", "amount"]]
    ref_df = ref_df.rename(columns={"type": "tx_type"})

    # 2. Load live production predictions from PostgreSQL
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname="fraud_db",
        user="admin",
        password="password",
    )
    curr_df = pd.read_sql(
        "SELECT step, tx_type, amount FROM fraud_predictions;",
        conn,
    )
    conn.close()

    if curr_df.empty:
        raise ValueError("No rows in fraud_predictions. Run producer and consumer first.")

    # 3. Run Evidently Data Drift Preset
    report = Report([DataDriftPreset()])
    eval_result = report.run(current_data=curr_df, reference_data=ref_df)

    output_path = "reports/drift_report.html"
    eval_result.save_html(output_path)
    print(f"Drift report generated successfully at: {output_path}")


if __name__ == "__main__":
    generate_drift_report()
