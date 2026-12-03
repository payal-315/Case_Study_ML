from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from app.config import MODEL_INPUTS

class TransactionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_amount: float = Field(gt=0, le=10_000_000)
    transaction_type: Literal["UPI", "Debit Card", "Credit Card", "Net Banking", "Wallet"]
    account_age_days: int = Field(ge=0, le=20_000)
    transaction_hour: int = Field(ge=0, le=23)
    international_transaction: bool
    failed_attempts: int = Field(ge=0, le=20)
    device_trust_score: int = Field(ge=0, le=100)
    transactions_last_24h: int = Field(ge=0, le=500)
    location_mismatch: bool
    previous_fraud_count: int = Field(ge=0, le=100)
    transaction_velocity: float = Field(ge=0, le=500)
    merchant_category: Literal["Retail", "Travel", "Electronics", "Grocery", "Dining", "Utilities", "Other"]
    channel: Literal["Mobile", "Web", "ATM", "Branch"]

class TransactionCreate(TransactionFeatures):
    customer_id: str | None = Field(default=None, min_length=3, max_length=40)

class TransactionRecord(TransactionCreate):
    transaction_id: str
    risk_category: str
    created_at: datetime

class TransactionBatchRequest(BaseModel):
    count: int = Field(default=100, ge=1, le=20_000)
    seed: int | None = None

class PredictionRequest(TransactionFeatures):
    transaction_id: str | None = None

class PredictionResponse(BaseModel):
    transaction_id: str
    prediction: str
    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    model_version: str

class PredictionRecord(BaseModel):
    transaction_id: str
    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    model_version: str
    created_at: datetime

def feature_dict(payload: TransactionFeatures) -> dict:
    return {key: getattr(payload, key) for key in MODEL_INPUTS}
