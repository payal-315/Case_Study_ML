FROM python:3.11-slim
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY ml ./ml
COPY dashboard ./dashboard
COPY README.md ./README.md
RUN mkdir -p /data /artifacts
ENV DATABASE_URL=sqlite:////data/fraud_detection.db MODEL_PATH=/artifacts/best_model.joblib METRICS_PATH=/artifacts/metrics.json
EXPOSE 8000 8001 8501
