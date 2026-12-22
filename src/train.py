from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.explain import explain_model

TARGET = "churn"
DROP = ["customer_id", TARGET]

def build_model(frame: pd.DataFrame, balance: bool = True) -> Pipeline:
    features = frame.drop(columns=DROP, errors="ignore")
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = features.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("numeric", numeric_pipe, numeric),
                              ("categorical", categorical_pipe, categorical)])
    model = XGBClassifier(n_estimators=350, max_depth=4, learning_rate=.04,
                          subsample=.85, colsample_bytree=.85, reg_lambda=2,
                          objective="binary:logistic", eval_metric="logloss",
                          random_state=42, n_jobs=4)
    steps = [("preprocess", prep)]
    if balance:
        # SMOTEENN oversamples churners (SMOTE) and removes noisy, overlapping rows (ENN).
        # In an imblearn Pipeline the sampler runs only during fit, so it touches the
        # training split only; the test split keeps its real class balance.
        steps.append(("balance", SMOTEENN(random_state=42)))
    steps.append(("model", model))
    return Pipeline(steps)

def run(input_path: str, output_dir: str, balance: bool = True, explain: bool = True) -> dict:
    df = pd.read_csv(input_path)
    required = {TARGET, "customer_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain {sorted(required)}")
    if df[TARGET].nunique() != 2:
        raise ValueError("Target must contain both churn classes.")
    X, y = df.drop(columns=DROP), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=42, stratify=y)
    pipeline = build_model(df, balance=balance)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= .5).astype(int)
    metrics = {
        "dataset_type": "synthetic_demo", "rows": int(len(df)),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "class_balancing": "SMOTEENN (training split only)" if balance else "none",
        "churn_rate": round(float(y.mean()), 4), "threshold": .5,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
        "confusion_matrix_labels_0_1": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "caveat": "Metrics are from generated synthetic data and are not evidence of real-world churn performance."
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_churn": y_test.to_numpy(), "predicted_churn": predictions,
                  "churn_probability": probabilities.round(6)}).to_csv(out / "test_predictions.csv", index=False)
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = pd.DataFrame({"feature": names, "importance": model.feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    if explain:
        explain_model(pipeline, X_test, out)
    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/synthetic_customer_churn.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--no-balance", action="store_true", help="Train without SMOTEENN (baseline).")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP explanations.")
    args = parser.parse_args()
    run(args.input, args.output_dir, balance=not args.no_balance, explain=not args.no_shap)
