from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base

def utc_now():
    return datetime.now(timezone.utc)

class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    transaction_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    customer_id: Mapped[str] = mapped_column(String(40), index=True)
    transaction_amount: Mapped[float] = mapped_column(Float)
    transaction_type: Mapped[str] = mapped_column(String(30))
    account_age_days: Mapped[int] = mapped_column(Integer)
    transaction_hour: Mapped[int] = mapped_column(Integer)
    international_transaction: Mapped[bool] = mapped_column(Boolean)
    failed_attempts: Mapped[int] = mapped_column(Integer)
    device_trust_score: Mapped[int] = mapped_column(Integer)
    transactions_last_24h: Mapped[int] = mapped_column(Integer)
    location_mismatch: Mapped[bool] = mapped_column(Boolean)
    previous_fraud_count: Mapped[int] = mapped_column(Integer)
    transaction_velocity: Mapped[float] = mapped_column(Float)
    merchant_category: Mapped[str] = mapped_column(String(40))
    channel: Mapped[str] = mapped_column(String(30))
    risk_category: Mapped[str] = mapped_column(String(30), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    transaction_id: Mapped[str] = mapped_column(String(40), index=True)
    predicted_class: Mapped[str] = mapped_column(String(30))
    confidence: Mapped[float] = mapped_column(Float)
    probabilities_json: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
