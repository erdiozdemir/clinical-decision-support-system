"""
Model training — XGBoost classifier with cross-validation and evaluation.
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier


def train_model(
    df: pd.DataFrame,
    target_col: str = "response",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Train XGBoost classifier.

    Returns:
        (model, X_test, y_test, metrics_dict)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    metrics = evaluate_model(model, X_test, y_test)
    return model, X_test, y_test, metrics


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute accuracy, AUC, confusion matrix, and classification report."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "feature_names": list(X_test.columns),
    }
    return metrics


def save_model(model, path: str | Path = "model.pkl") -> None:
    """Serialize model with joblib."""
    joblib.dump(model, path)
    print(f"Model saved -> {path}")


def load_model(path: str | Path = "model.pkl"):
    """Load serialized model."""
    return joblib.load(path)


def save_metrics(metrics: dict, path: str | Path = "data/processed/metrics.json") -> None:
    """Save evaluation metrics as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved -> {path}")
