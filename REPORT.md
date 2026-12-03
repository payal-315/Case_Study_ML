# Smart Banking Transaction Risk Classification Report

## Objective and scope

This project demonstrates a simulated end-to-end transaction risk workflow: generate and store banking-style records through a REST API, train and compare multiclass classifiers, expose predictions through a second API, and inspect activity in a Streamlit dashboard. The four target classes are Normal, Suspicious, High Risk, and Fraudulent.

**Educational simulation:** predictions should not be used independently to block real financial transactions. The labels are synthetic rules with a small amount of adjacent-class noise; they do not represent verified fraud outcomes.

## Data and features

The SQLite database contains 15,000 records submitted through `POST /api/transactions/generate`. The 13 model inputs are amount, transaction type, account age, transaction hour, international flag, failed attempts, device trust, recent transaction count, location mismatch, prior fraud count, transaction velocity, merchant category, and channel. Transaction/customer IDs and `risk_category` are excluded from the feature matrix.

| Risk class | Records | Share |
|---|---:|---:|
| Normal | 10,962 | 73.08% |
| Suspicious | 2,537 | 16.91% |
| High Risk | 1,346 | 8.97% |
| Fraudulent | 155 | 1.03% |

The training pipeline imputes numeric and categorical values, scales numeric fields, one-hot encodes categories, and uses a stratified 78/22 train/test split. It tunes Logistic Regression, Decision Tree, Random Forest, and class-weighted XGBoost with three-fold stratified cross-validation, selecting by macro F1.

## Holdout evaluation

The best candidate was class-weighted XGBoost, selected by macro F1. The holdout contains 3,300 examples.

| Candidate | Holdout accuracy | Holdout macro F1 |
|---|---:|---:|
| Logistic Regression | 86.45% | 0.731 |
| Decision Tree | 92.33% | 0.710 |
| Random Forest | 96.24% | 0.752 |
| XGBoost | 95.97% | 0.820 |

| Metric | Result |
|---|---:|
| Accuracy | 95.97% |
| Macro precision | 83.13% |
| Macro recall | 81.07% |
| Macro F1 | 82.00% |
| Weighted F1 | 95.91% |
| Multiclass ROC-AUC (OvR) | 0.9759 |
| Fraudulent precision | 51.43% |
| Fraudulent recall | 52.94% |
| Fraudulent F1 | 52.17% |

Accuracy alone is misleading here: a model that always predicts Normal would be about 73.1% accurate while missing every fraudulent transaction. The confusion matrix, macro scores, and Fraudulent recall are therefore reported alongside accuracy. Even with class weighting, this simulation misses some Fraudulent examples and flags some lower-risk examples; the output is not suitable for real transaction decisions.

## Services and run instructions

See [README.md](README.md) for setup, Docker instructions, and endpoint documentation. Generate data with `python -m ml.ingest --count 15000`, train with `python -m ml.train`, then launch both FastAPI services and the Streamlit dashboard. The best pipeline is saved as `artifacts/best_model.joblib`, with metrics in `artifacts/metrics.json`.
