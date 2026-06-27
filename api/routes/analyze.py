"""Full clinical pipeline route — /analyze."""
import sys
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from api.schemas import AnalyzeRequest, AnalyzeResponse
from src.inference.runner import run_patient_pipeline
from src.data.load_data import (
    load_expression_from_upload,
    load_mutation_from_upload,
    extract_patient_row,
)
from src.db.database import get_db

router = APIRouter(prefix="/analyze", tags=["Clinical Pipeline"])

_model = None
_scaler = None
_feature_names: list = []


def set_pipeline_context(model, scaler, feature_names: list):
    global _model, _scaler, _feature_names
    _model = model
    _scaler = scaler
    _feature_names = feature_names


@router.post("", response_model=AnalyzeResponse)
def analyze_patient(req: AnalyzeRequest, db: Session = Depends(get_db)):
    """Run the full 13-step pipeline from JSON expression + mutation data."""
    if _model is None or _scaler is None:
        raise HTTPException(
            503,
            "Model or scaler not loaded. Run 'python src/pipeline.py' first.",
        )

    result = run_patient_pipeline(
        patient_id=req.patient_id,
        expression=req.expression,
        mutations=req.mutations,
        model=_model,
        scaler=_scaler,
        feature_names=_feature_names,
        cancer_type=req.cancer_type,
        stage=req.stage,
        db=db,
        version_mode=req.version_mode or "new",
    )

    if not result.get("pipeline_complete"):
        raise HTTPException(422, detail=result)

    return AnalyzeResponse(**result)


@router.post("/upload", response_model=AnalyzeResponse)
async def analyze_upload(
    expression_file: UploadFile = File(..., description="Gene expression CSV"),
    mutation_file: UploadFile = File(..., description="Mutation profile CSV"),
    patient_id: str = Form(..., example="P001"),
    cancer_type: Optional[str] = Form(None),
    stage: Optional[str] = Form(None),
    version_mode: Optional[str] = Form("new"),
    db: Session = Depends(get_db),
):
    """Run the full 13-step pipeline from uploaded CSV files."""
    if _model is None or _scaler is None:
        raise HTTPException(
            503,
            "Model or scaler not loaded. Run 'python src/pipeline.py' first.",
        )

    expr_bytes = await expression_file.read()
    mut_bytes = await mutation_file.read()

    try:
        expr_df = load_expression_from_upload(expr_bytes)
        mut_df = load_mutation_from_upload(mut_bytes)
        expr_row = extract_patient_row(expr_df, patient_id)
        mut_row = extract_patient_row(mut_df, patient_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, f"Failed to parse CSV files: {exc}") from exc

    pid = str(expr_row.index[0])
    result = run_patient_pipeline(
        patient_id=pid,
        expr_df=expr_row,
        mut_df=mut_row,
        model=_model,
        scaler=_scaler,
        feature_names=_feature_names,
        cancer_type=cancer_type,
        stage=stage,
        db=db,
        version_mode=version_mode or "new",
    )

    if not result.get("pipeline_complete"):
        raise HTTPException(422, detail=result)

    return AnalyzeResponse(**result)
