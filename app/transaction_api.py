from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, text
from sqlalchemy.orm import Session
from app.database import Base, engine, get_db
from app.models import Transaction
from app.schemas import TransactionBatchRequest, TransactionRecord
from ml.generator import generate_transactions

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Transaction Generation API", version="1.0.0", description="Synthetic banking transaction ingestion service.")

@app.post("/api/transactions/generate", status_code=201)
def generate(payload: TransactionBatchRequest, db: Session = Depends(get_db)):
    rows = generate_transactions(payload.count, payload.seed)
    records = [Transaction(**row) for row in rows]
    db.add_all(records)
    db.commit()
    return {"status": "success", "count": len(records), "transaction_ids": [row.transaction_id for row in records[:10]], "message": "Transactions generated successfully"}

@app.get("/api/transactions")
def list_transactions(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), risk_category: str | None = None, db: Session = Depends(get_db)):
    query = db.query(Transaction)
    if risk_category:
        query = query.filter(Transaction.risk_category == risk_category)
    total = query.count()
    rows = query.order_by(Transaction.id).offset(offset).limit(limit).all()
    return {"total": total, "limit": limit, "offset": offset, "items": [TransactionRecord.model_validate(row, from_attributes=True) for row in rows]}

@app.get("/api/transactions/{transaction_id}")
def get_transaction(transaction_id: str, db: Session = Depends(get_db)):
    row = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return TransactionRecord.model_validate(row, from_attributes=True)

@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "healthy", "database": "connected", "transaction_count": db.query(func.count(Transaction.id)).scalar()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc
