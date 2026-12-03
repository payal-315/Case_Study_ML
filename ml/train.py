from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import warnings
from ml.estimators import BalancedXGBClassifier

def build_estimators(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed), {
            "classifier__C": [0.15, 0.7, 2.0],
        }),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed), {
            "classifier__max_depth": [6, 12, None], "classifier__min_samples_leaf": [2, 8, 20],
        }),
        "Random Forest": (RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=seed), {
            "classifier__n_estimators": [180, 300], "classifier__max_depth": [None, 18],
            "classifier__min_samples_leaf": [1, 3],
        }),
    }
    try:
        if BalancedXGBClassifier is None:
            raise ImportError("XGBoost is unavailable")
        models["XGBoost"] = (BalancedXGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
            n_estimators=220, n_jobs=-1, random_state=seed, tree_method="hist"), {
                "classifier__n_estimators": [160, 260], "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.04, 0.1],
            })
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        models["Gradient Boosting (XGBoost fallback)"] = (HistGradientBoostingClassifier(random_state=seed), {
            "classifier__learning_rate": [0.05, 0.1], "classifier__max_leaf_nodes": [15, 31],
        })
    return models

def main():
    parser = argparse.ArgumentParser(description="Train, compare, and serialize multiclass transaction-risk models.")
    parser.add_argument("--database-url", help="Override DATABASE_URL, useful for the Docker shared database volume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=os.getenv("MODEL_PATH", "artifacts/best_model.joblib"))
    parser.add_argument("--metrics-path", default=os.getenv("METRICS_PATH", "artifacts/metrics.json"))
    args = parser.parse_args()
    if args.database_url:
        os.environ["DATABASE_URL"] = args.database_url

    import joblib
    import numpy as np
    import pandas as pd
    from sqlalchemy.orm import Session
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
        confusion_matrix, roc_auc_score)
    from app.config import MODEL_INPUTS, RISK_CLASSES
    from app.database import Base, engine
    from app.models import Transaction

    Base.metadata.create_all(bind=engine)
    with Session(engine) as session:
        records = session.query(Transaction).all()
        rows = [{column: getattr(row, column) for column in MODEL_INPUTS} | {"risk_category": row.risk_category} for row in records]
    if len(rows) < 100:
        raise SystemExit(f"Need at least 100 API-generated transactions; found {len(rows)}. Run `python -m ml.ingest --count 15000` first.")
    data = pd.DataFrame(rows).dropna(subset=["risk_category"])
    present_classes = [label for label in RISK_CLASSES if label in set(data.risk_category)]
    if len(present_classes) < 2:
        raise SystemExit("At least two risk categories are needed for stratified model training.")
    X = data[MODEL_INPUTS].copy()  # Explicit feature allowlist; risk_category and IDs never enter X.
    y = data["risk_category"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.22, random_state=args.seed, stratify=y)
    numeric = [name for name in MODEL_INPUTS if name not in {"transaction_type", "merchant_category", "channel"}]
    categorical = ["transaction_type", "merchant_category", "channel"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    labels = sorted(y.unique())
    label_to_int = {name: index for index, name in enumerate(labels)}
    y_train_encoded = y_train.map(label_to_int)
    y_test_encoded = y_test.map(label_to_int)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
    results, candidates = {}, []
    for name, (classifier, params) in build_estimators(args.seed).items():
        pipeline = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
        search = RandomizedSearchCV(pipeline, params, n_iter=min(3, max(1, np.prod([len(v) for v in params.values()]))),
            scoring="f1_macro", cv=cv, n_jobs=1, refit=True, random_state=args.seed, error_score="raise")
        train_target = y_train_encoded if name == "XGBoost" else y_train
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, train_target)
        model = search.best_estimator_
        pred_raw = model.predict(X_test)
        pred = np.array([labels[int(item)] for item in pred_raw]) if name == "XGBoost" else pred_raw
        probabilities = model.predict_proba(X_test)
        results[name] = {"best_cv_macro_f1": float(search.best_score_), "best_params": search.best_params_,
                         "accuracy": float(accuracy_score(y_test, pred)),
                         "macro_f1": float(precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)[2])}
        candidates.append((results[name]["macro_f1"], name, model, probabilities))
        print(f"{name}: holdout macro-F1={results[name]['macro_f1']:.4f}, accuracy={results[name]['accuracy']:.4f}")

    _, winner_name, winner, winner_probs = max(candidates, key=lambda item: item[0])
    winner_pred = winner.predict(X_test)
    if winner_name == "XGBoost":
        winner_pred = np.array([labels[int(item)] for item in winner_pred])
    class_order = labels
    per_class = precision_recall_fscore_support(y_test, winner_pred, labels=class_order, zero_division=0)
    try:
        if winner_name == "XGBoost":
            # XGBoost estimator trains on encoded targets, already in sorted-label order.
            auc = roc_auc_score(y_test_encoded, winner_probs, multi_class="ovr", labels=list(range(len(labels))))
        else:
            auc = roc_auc_score(y_test, winner_probs, multi_class="ovr", labels=class_order)
    except ValueError:
        auc = None
    report = classification_report(y_test, winner_pred, labels=class_order, output_dict=True, zero_division=0)
    metric_payload = {
        "status": "ready", "model_name": winner_name, "model_version": "1.0",
        "n_samples": int(len(data)), "train_samples": int(len(X_train)), "test_samples": int(len(X_test)),
        "class_distribution": {str(k): int(v) for k, v in data.risk_category.value_counts().to_dict().items()},
        "accuracy": float(accuracy_score(y_test, winner_pred)),
        "macro_precision": float(precision_recall_fscore_support(y_test, winner_pred, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(y_test, winner_pred, average="macro", zero_division=0)[1]),
        "macro_f1": float(precision_recall_fscore_support(y_test, winner_pred, average="macro", zero_division=0)[2]),
        "weighted_precision": float(precision_recall_fscore_support(y_test, winner_pred, average="weighted", zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(y_test, winner_pred, average="weighted", zero_division=0)[1]),
        "weighted_f1": float(precision_recall_fscore_support(y_test, winner_pred, average="weighted", zero_division=0)[2]),
        "roc_auc_ovr": float(auc) if auc is not None else None,
        "classes": class_order, "confusion_matrix": confusion_matrix(y_test, winner_pred, labels=class_order).tolist(),
        "classification_report": report,
        "per_class": {label: {"precision": float(per_class[0][index]), "recall": float(per_class[1][index]),
                               "f1": float(per_class[2][index]), "support": int(per_class[3][index])}
                      for index, label in enumerate(class_order)},
        "model_comparison": results,
        "accuracy_note": "Accuracy can hide missed rare fraud: inspect Fraudulent recall/F1 and the confusion matrix alongside macro F1.",
        "label_note": "Synthetic rule-based labels are a teaching signal, not independently verified fraud outcomes.",
    }
    model_path, metrics_path = Path(args.model_path), Path(args.metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator": winner, "classes": class_order, "model_name": winner_name,
                 "model_version": "1.0", "feature_names": MODEL_INPUTS}, model_path)
    metrics_path.write_text(json.dumps(metric_payload, indent=2), encoding="utf-8")
    print(f"Selected {winner_name}. Saved model to {model_path} and metrics to {metrics_path}.")
    print(json.dumps({"accuracy": metric_payload["accuracy"], "macro_f1": metric_payload["macro_f1"],
                      "fraudulent_recall": metric_payload.get("per_class", {}).get("Fraudulent", {}).get("recall"),
                      "roc_auc_ovr": metric_payload["roc_auc_ovr"]}, indent=2))

if __name__ == "__main__":
    main()
