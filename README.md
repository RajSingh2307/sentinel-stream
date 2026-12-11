# SentinelStream: Real-Time Fraud Detection System

An end-to-end, low-latency ML pipeline that ingests financial transaction streams via Redis, scores them in real time with a LightGBM model served through FastAPI, persists audit trails in PostgreSQL, and monitors feature drift using Evidently AI.

## Architecture

```mermaid
flowchart LR
    A[PaySim Producer] -->|XADD| B[(Redis Streams)]
    B -->|XREAD| C[Stream Consumer]
    C -->|POST /predict| D[FastAPI Scoring Service]
    E[(MLflow SQLite Registry)] -->|Load Model| D
    D -->|Probability + Top Factors| C
    C -->|Audit Log + Latency| F[(PostgreSQL)]
    F --> G[Evidently AI Drift Monitor]
    G --> H[HTML Drift Report]
