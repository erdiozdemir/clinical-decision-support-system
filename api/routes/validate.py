"""Validation endpoint — pre-flight checks before prediction."""
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.validator import validate_all, REQUIRED_EXPRESSION_GENES
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/validate", tags=["Validation"])

VALID_STAGES = {"I", "II", "III", "IV"}
VALID_CANCER = {"LUAD", "BRCA", "COAD", "GBM"}


class ValidateRequest(BaseModel):
    patient_id: str
    expression: dict[str, float] = Field(default_factory=dict)
    mutations: dict[str, int] = Field(default_factory=dict)
    cancer_type: Optional[str] = None
    stage: Optional[str] = None
    expression_uploaded: bool = False
    mutation_uploaded: bool = False


def run_validation_checks(
    patient_id: str,
    expression: dict,
    mutations: dict,
    cancer_type: str = None,
    stage: str = None,
    expression_uploaded: bool = False,
    mutation_uploaded: bool = False,
    db=None,
) -> dict:
    """Build step-by-step validation checklist for V1 upload flow."""
    steps = []

    expr_ok = bool(expression) or expression_uploaded
    steps.append({
        "step": "expression_uploaded",
        "label": "Expression uploaded",
        "passed": expr_ok,
        "message": "Expression data present" if expr_ok else "Upload expression CSV or enter values",
    })

    mut_ok = bool(mutations) or mutation_uploaded
    steps.append({
        "step": "mutation_uploaded",
        "label": "Mutation uploaded",
        "passed": mut_ok,
        "message": "Mutation data present" if mut_ok else "Upload mutation CSV or enter flags",
    })

    pid_ok = bool(patient_id and patient_id.strip())
    steps.append({
        "step": "patient_id",
        "label": "Patient ID set",
        "passed": pid_ok,
        "message": patient_id if pid_ok else "Enter a patient ID",
    })

    patient_match = True
    if expression and mutations:
        expr_df = pd.DataFrame([expression], index=[patient_id])
        mut_df = pd.DataFrame([mutations], index=[patient_id])
        validation = validate_all(expr_df, mut_df)
        genes_ok = validation["valid"]
        steps.append({
            "step": "genes_checked",
            "label": "Genes checked",
            "passed": genes_ok,
            "message": f"{validation['summary']['genes_found']} genes, "
                       f"{validation['summary']['mutations_found']} mutations",
        })
        if not genes_ok:
            errs = (
                validation.get("expression", {}).get("errors", [])
                + validation.get("mutation", {}).get("errors", [])
            )
            if errs:
                steps[-1]["message"] += f" — {errs[0]}"
        patient_match = genes_ok
    elif expression_uploaded and mutation_uploaded:
        steps.append({
            "step": "genes_checked",
            "label": "Genes checked",
            "passed": True,
            "message": "CSV files loaded (run Validate after both files selected)",
        })
    else:
        steps.append({
            "step": "genes_checked",
            "label": "Genes checked",
            "passed": False,
            "message": "Waiting for expression + mutation data",
        })

    stage_ok = stage in VALID_STAGES if stage else False
    steps.append({
        "step": "stage_checked",
        "label": "Stage checked",
        "passed": stage_ok,
        "message": f"Stage {stage}" if stage_ok else "Select Stage I–IV",
    })

    cancer_ok = cancer_type in VALID_CANCER if cancer_type else False
    steps.append({
        "step": "cancer_checked",
        "label": "Cancer type checked",
        "passed": cancer_ok,
        "message": cancer_type if cancer_ok else "Select cancer type",
    })

    ready = all(s["passed"] for s in steps)
    steps.append({
        "step": "ready",
        "label": "Ready for prediction",
        "passed": ready,
        "message": "All checks passed" if ready else "Complete remaining checks",
    })

    exists = crud.patient_exists(db, patient_id) if db and pid_ok else False

    return {
        "valid": ready,
        "ready_for_prediction": ready,
        "patient_exists": exists,
        "steps": steps,
        "required_genes": REQUIRED_EXPRESSION_GENES,
    }


@router.post("")
def validate_patient(req: ValidateRequest, db: Session = Depends(get_db)):
    return run_validation_checks(
        patient_id=req.patient_id,
        expression=req.expression,
        mutations=req.mutations,
        cancer_type=req.cancer_type,
        stage=req.stage,
        expression_uploaded=req.expression_uploaded,
        mutation_uploaded=req.mutation_uploaded,
        db=db,
    )


@router.get("/patient/{patient_id}/exists")
def check_patient_exists(patient_id: str, db: Session = Depends(get_db)):
    exists = crud.patient_exists(db, patient_id)
    versions = crud.get_patient_versions(db, patient_id) if exists else []
    return {
        "patient_id": patient_id,
        "exists": exists,
        "version_count": len(versions),
    }
