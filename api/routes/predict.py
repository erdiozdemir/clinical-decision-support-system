"""Prediction route — /predict and /predict/batch."""
import sys
import json
import pandas as pd
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from api.schemas import PredictRequest, PredictResponse, ProbabilityBreakdown
from src.models.predict import predict as run_predict
from src.explainability.shap_analysis import explain, get_top_features
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/predict", tags=["Prediction"])

# Lazy-loaded globals (set by main.py on startup)
_model = None
_feature_names: list = []
_top_features_cache: list = []


def set_model(model, feature_names: list, top_features: list):
    global _model, _feature_names, _top_features_cache
    _model = model
    _feature_names = feature_names
    _top_features_cache = top_features


@router.post("", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest, db: Session = Depends(get_db)):
    if _model is None:
        raise HTTPException(503, "Model not loaded. Run the pipeline first.")

    # Align features to training columns
    row = {feat: req.features.get(feat, 0.0) for feat in _feature_names}
    result = run_predict(_model, row)

    # Persist to DB
    crud.get_or_create_patient(db, req.patient_id, req.cancer_type, req.stage)
    db_pred = crud.create_prediction(db, req.patient_id, result)

    # SHAP for this patient
    try:
        df_row = pd.DataFrame([row])
        shap_vals = explain(_model, df_row)
        top_features = get_top_features(shap_vals, _feature_names, n=10)
    except Exception:
        top_features = _top_features_cache[:10]

    return PredictResponse(
        patient_id=req.patient_id,
        prediction=result["prediction"],
        label=result["label"],
        confidence=result["confidence"],
        probabilities=ProbabilityBreakdown(**result["probabilities"]),
        top_features=top_features,
        prediction_id=db_pred.id,
    )


@router.post("/batch")
def predict_batch_endpoint(
    data: list[dict],
    db: Session = Depends(get_db),
):
    if _model is None:
        raise HTTPException(503, "Model not loaded.")

    results = []
    for item in data:
        patient_id = item.pop("patient_id", f"P_{len(results)}")
        row = {feat: item.get(feat, 0.0) for feat in _feature_names}
        result = run_predict(_model, row)
        result["patient_id"] = patient_id
        results.append(result)

    return {"predictions": results, "count": len(results)}
