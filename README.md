# Smart Banking Transaction Risk Classification

An end-to-end educational fraud detection simulation with two FastAPI services, SQLite storage, a multiclass training pipeline, and a Streamlit dashboard.

> **Educational simulation:** model predictions must not be used independently to block real financial transactions.

## Architecture

- `transaction_api`: Faker/NumPy transaction generation and transaction read endpoints.
- `prediction_api`: trained-model prediction, prediction history, evaluation metrics, and health.
- `ml`: reproducible data generation, API ingestion, model training, tuning, and evaluation.
- `dashboard`: Streamlit UI backed by the two APIs.
- `data/fraud_detection.db`: SQLite development database. Set `DATABASE_URL` for PostgreSQL.

The API payload follows the brief's suggested fields and adds `merchant_category` and `channel` for a total of 13 model inputs. Identifiers and `risk_category` are excluded from model features.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DATABASE_URL = "sqlite:///./data/fraud_detection.db"
uvicorn app.transaction_api:app --reload --port 8000
# second terminal
$env:DATABASE_URL = "sqlite:///./data/fraud_detection.db"
uvicorn app.prediction_api:app --reload --port 8001
# third terminal: generate 15,000 records through the API
python -m ml.ingest --count 15000 --api-url http://localhost:8000
# train and save the best model
python -m ml.train
# dashboard
streamlit run dashboard/streamlit_app.py
```

Transaction generation: `POST /api/transactions/generate` with `{"count": 100}` (1–20,000). Optional single-record override fields can also be passed. Training requires at least 100 stored records and produces `artifacts/best_model.joblib` and `artifacts/metrics.json`.

## Docker

```sh
docker compose up --build
```

Services: transaction API `:8000`, prediction API `:8001`, dashboard `:8501`. The compose stack persists SQLite and model artifacts in named volumes. Train from a shell in the prediction container with `docker compose exec prediction-api python -m ml.train --database-url sqlite:////data/fraud_detection.db` after generating data through the API.

## API routes

| Service | Route | Purpose |
|---|---|---|
| Transaction | `POST /api/transactions/generate` | Generate and persist a batch |
| Transaction | `GET /api/transactions` | Page through transaction records |
| Transaction | `GET /api/transactions/{id}` | Fetch one record by transaction ID |
| Transaction | `GET /api/health` | Service and database health |
| Prediction | `POST /api/ml/predict` | Return class and all four probabilities; stores history |
| Prediction | `GET /api/ml/predictions` | Page through prediction history |
| Prediction | `GET /api/ml/metrics` | Return evaluation metrics |
| Prediction | `GET /api/health` | Service and model health |

## ML notes

The seeded labels are intentionally noisy rule-based simulation labels, not real fraud outcomes. Training uses a stratified holdout, train-only preprocessing, class weighting, and randomized hyperparameter search across Logistic Regression, Decision Tree, Random Forest, and XGBoost (with a scikit-learn fallback if XGBoost is not installed). Accuracy is reported alongside macro/weighted precision, recall and F1, per-class scores, confusion matrix, classification report, and one-vs-rest multiclass ROC-AUC. High scores should be interpreted in light of the synthetic label-generation process.

## Project structure

```text
app/                 schemas, persistence, and both FastAPI services
ml/                  synthetic generator, API ingestion, model training
dashboard/           Streamlit dashboard
artifacts/           saved model and evaluation output (created by training)
data/                local SQLite database (created at runtime)
```
