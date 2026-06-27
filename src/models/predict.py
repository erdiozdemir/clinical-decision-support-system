"""
Prediction module — inference for single patients and batch.
"""
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from .train import load_model
except ImportError:
    from src.models.train import load_model



def predict(model, new_data: pd.DataFrame | dict) -> dict:
    """Predict drug response for a single patient.

    Args:
        model: Trained XGBClassifier.
        new_data: DataFrame row or dict of feature values.
    Returns:
        dict with 'prediction', 'confidence', 'probabilities'.
    """
    if isinstance(new_data, dict):
        new_data = pd.DataFrame([new_data])

    prediction = int(model.predict(new_data)[0])
    probabilities = model.predict_proba(new_data)[0].tolist()
    confidence = float(max(probabilities))

    return {
        "prediction": prediction,
        "label": "Responder" if prediction == 1 else "Non-Responder",
        "confidence": round(confidence * 100, 2),
        "probabilities": {
            "non_responder": round(probabilities[0] * 100, 2),
            "responder": round(probabilities[1] * 100, 2),
        },
    }


def predict_batch(model, df: pd.DataFrame, target_col: str = "response") -> pd.DataFrame:
    """Run batch inference. Drops target column if present."""
    X = df.drop(columns=[target_col], errors="ignore")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    results = df.copy()
    results["predicted_response"] = predictions
    results["confidence_pct"] = (probabilities.max(axis=1) * 100).round(2)
    results["prob_responder"] = (probabilities[:, 1] * 100).round(2)
    return results
