import json
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy.orm import Session
from app.config import METRICS_PATH, MODEL_PATH, MODEL_INPUTS, RISK_CLASSES
from app.database import Base, engine, get_db
from app.models import Prediction
from app.schemas import PredictionRecord, PredictionRequest, PredictionResponse
from app.schemas import feature_dict

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Transaction Risk Prediction API", version="1.0.0", description="Multiclass transaction-risk scoring service.")
_bundle = None

def load_bundle():
    global _bundle
    if _bundle is None and MODEL_PATH.exists():
        import joblib
        _bundle = joblib.load(MODEL_PATH)
    return _bundle

@app.post("/api/ml/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, db: Session = Depends(get_db)):
    bundle = load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not trained yet. Run `python -m ml.train` first.")
    if payload.transaction_id is None:
        from uuid import uuid4
        transaction_id = f"LIVE-{uuid4().hex[:12].upper()}"
    else:
        transaction_id = payload.transaction_id
    row = feature_dict(payload)
    frame = __import__("pandas").DataFrame([row], columns=MODEL_INPUTS)
    estimator = bundle["estimator"]
    predicted_raw = estimator.predict(frame)[0]
    class_names = list(bundle["classes"])
    predicted = class_names[int(predicted_raw)] if bundle.get("model_name") == "XGBoost" else str(predicted_raw)
    raw_probs = estimator.predict_proba(frame)[0]
    labels = class_names
    probabilities = {label: float(prob) for label, prob in zip(labels, raw_probs)}
    for label in RISK_CLASSES:
        probabilities.setdefault(label, 0.0)
    confidence = probabilities[predicted]
    version = str(bundle.get("model_version", "1.0"))
    db.add(Prediction(transaction_id=transaction_id, predicted_class=predicted, confidence=confidence,
                      probabilities_json=json.dumps(probabilities), model_version=version))
    db.commit()
    return PredictionResponse(transaction_id=transaction_id, prediction=predicted, predicted_class=predicted,
                              confidence=confidence, class_probabilities=probabilities, model_version=version)

@app.get("/api/ml/predictions")
def history(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    query = db.query(Prediction)
    total = query.count()
    rows = query.order_by(Prediction.id.desc()).offset(offset).limit(limit).all()
    items = [PredictionRecord(transaction_id=row.transaction_id, predicted_class=row.predicted_class,
                              confidence=row.confidence, class_probabilities=json.loads(row.probabilities_json),
                              model_version=row.model_version, created_at=row.created_at) for row in rows]
    return {"total": total, "limit": limit, "offset": offset, "items": items}

@app.get("/api/ml/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return {"status": "not_trained", "message": "Run `python -m ml.train` to create evaluation metrics."}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

@app.get("/api/health")
def health():
    bundle = load_bundle()
    return {"status": "healthy", "model_loaded": bundle is not None,
            "model_path": str(MODEL_PATH), "model_version": bundle.get("model_version") if bundle else None}
