from __future__ import annotations
import numpy as np
from faker import Faker
from app.config import MODEL_INPUTS, RISK_CLASSES

TYPES = ["UPI", "Debit Card", "Credit Card", "Net Banking", "Wallet"]
MERCHANTS = ["Retail", "Travel", "Electronics", "Grocery", "Dining", "Utilities", "Other"]
CHANNELS = ["Mobile", "Web", "ATM", "Branch"]

def generate_transactions(count: int, seed: int | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    fake = Faker()
    if seed is not None:
        Faker.seed(seed)
    rows = []
    for index in range(count):
        amount = round(float(np.clip(rng.lognormal(7.8, 1.05), 25, 900_000)), 2)
        txn_type = str(rng.choice(TYPES, p=[.36, .2, .2, .14, .1]))
        age = int(rng.integers(0, 8000))
        hour = int(rng.integers(0, 24))
        international = bool(rng.random() < .075)
        attempts = int(min(rng.poisson(.18), 8))
        trust = int(np.clip(rng.normal(78, 17), 0, 100))
        velocity = round(float(np.clip(rng.gamma(2.0, 1.4), 0, 40)), 2)
        last_day = int(np.clip(round(velocity * 1.25 + rng.normal(2, 2)), 0, 50))
        mismatch = bool(rng.random() < .08)
        prior_fraud = int(min(rng.poisson(.12), 8))
        merchant = str(rng.choice(MERCHANTS))
        channel = str(rng.choice(CHANNELS, p=[.54, .27, .15, .04]))

        # Risk labels follow escalating signals with occasional adjacent-class noise.
        score = (int(amount > 180_000) + int(amount > 450_000) + int(international) * 2
                 + attempts * 1.1 + int(trust < 35) * 2 + int(mismatch) * 2
                 + int(hour <= 4) + int(age < 30) + prior_fraud * 1.7
                 + int(last_day > 15) + int(velocity > 12) + int(txn_type == "Wallet"))
        base_index = 3 if score >= 5 else 2 if score >= 3 else 1 if score >= 2 else 0
        if rng.random() < 0.04:
            base_index = int(np.clip(base_index + rng.choice([-1, 1]), 0, len(RISK_CLASSES) - 1))
        sampled = RISK_CLASSES[base_index]
        rows.append({
            "transaction_id": f"TXN-{fake.uuid4()}",
            "customer_id": f"CUST{rng.integers(1, max(2_000, count // 3)):07d}",
            "transaction_amount": amount,
            "transaction_type": txn_type,
            "account_age_days": age,
            "transaction_hour": hour,
            "international_transaction": international,
            "failed_attempts": attempts,
            "device_trust_score": trust,
            "transactions_last_24h": last_day,
            "location_mismatch": mismatch,
            "previous_fraud_count": prior_fraud,
            "transaction_velocity": velocity,
            "merchant_category": merchant,
            "channel": channel,
            "risk_category": sampled,
        })
    return rows

def model_feature_frame(rows):
    import pandas as pd
    return pd.DataFrame([{name: row[name] for name in MODEL_INPUTS} for row in rows])
