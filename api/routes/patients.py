"""Patient management routes — registry, versions, history, delete."""
import sys
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from api.schemas import PatientOut, PredictionOut
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/patients", tags=["Patients"])


@router.get("", response_model=list[PatientOut])
def list_patients(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return crud.get_patients(db, skip=skip, limit=limit)


@router.get("/registry")
def patient_registry(db: Session = Depends(get_db)):
    """Enriched patient list for V2 Patients page."""
    registry = crud.get_patient_registry(db)
    return {"patients": registry, "count": len(registry)}


@router.get("/{patient_id}/history")
def patient_history(patient_id: str, db: Session = Depends(get_db)):
    history = crud.get_patient_history(db, patient_id)
    if not history:
        raise HTTPException(404, f"Patient '{patient_id}' not found")
    return history


@router.get("/{patient_id}/versions")
def patient_versions(patient_id: str, db: Session = Depends(get_db)):
    if not crud.patient_exists(db, patient_id):
        raise HTTPException(404, f"Patient '{patient_id}' not found")
    versions = crud.get_patient_versions(db, patient_id)
    return {
        "patient_id": patient_id,
        "versions": [
            {
                "version_id": v.id,
                "version_number": v.version_number,
                "stage": v.stage,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in versions
        ],
    }


@router.get("/{patient_id}/predictions", response_model=list[PredictionOut])
def get_patient_predictions(patient_id: str, db: Session = Depends(get_db)):
    preds = crud.get_predictions_for_patient(db, patient_id)
    if not preds:
        raise HTTPException(404, f"No predictions found for {patient_id}")
    return preds


@router.get("/predictions/all", response_model=list[PredictionOut])
def list_all_predictions(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return crud.get_all_predictions(db, skip=skip, limit=limit)


@router.delete("/{patient_id}")
def delete_patient(patient_id: str, db: Session = Depends(get_db)):
    if not crud.delete_patient(db, patient_id):
        raise HTTPException(404, f"Patient '{patient_id}' not found")
    return {"deleted": True, "patient_id": patient_id}
