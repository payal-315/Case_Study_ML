import os
from pathlib import Path

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/fraud_detection.db")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/best_model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", "artifacts/metrics.json"))
MODEL_INPUTS = [
    "transaction_amount", "transaction_type", "account_age_days", "transaction_hour",
    "international_transaction", "failed_attempts", "device_trust_score",
    "transactions_last_24h", "location_mismatch", "previous_fraud_count",
    "transaction_velocity", "merchant_category", "channel",
]
RISK_CLASSES = ["Normal", "Suspicious", "High Risk", "Fraudulent"]
