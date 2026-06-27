"""
Analysis endpoints — pathway scores, risk stratification,
drug recommendations, and clinical interpretations.
"""
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/analysis", tags=["Analysis"])


@router.get("/{patient_id}/pathways")
def get_pathways(patient_id: str, db: Session = Depends(get_db)):
    """Get pathway activity scores for a patient."""
    ps = crud.get_pathway_scores(db, patient_id)
    if not ps:
        raise HTTPException(404, f"No pathway scores found for patient '{patient_id}'")
    return {
        "patient_id": patient_id,
        "pathways": {
            "MAPK":       ps.mapk,
            "PI3K":       ps.pi3k,
            "CELL_CYCLE": ps.cell_cycle,
            "P53":        ps.p53,
            "HER2":       ps.her2,
            "WNT":        ps.wnt,
            "VEGF":       ps.vegf,
            "ALK":        ps.alk,
        },
        "risk_score": ps.risk_score,
        "risk_level": ps.risk_level,
        "created_at": ps.created_at.isoformat() if ps.created_at else None,
    }


@router.get("/{patient_id}/risk")
def get_risk(patient_id: str, db: Session = Depends(get_db)):
    """Get molecular risk score and classification for a patient."""
    ps = crud.get_pathway_scores(db, patient_id)
    if not ps:
        raise HTTPException(404, f"No risk score found for patient '{patient_id}'")
    return {
        "patient_id": patient_id,
        "risk_score": ps.risk_score,
        "risk_level": ps.risk_level,
        "interpretation": {
            "HIGH":   "High-risk genomic profile. Aggressive tumor biology suspected.",
            "MEDIUM": "Intermediate-risk profile. Moderate oncogenic activity.",
            "LOW":    "Low-risk profile. Favorable genomic characteristics.",
        }.get(ps.risk_level, "Unknown"),
    }


@router.get("/{patient_id}/drugs")
def get_drugs(patient_id: str, db: Session = Depends(get_db)):
    """Get drug recommendations for a patient."""
    drugs = crud.get_drug_recommendations(db, patient_id)
    if not drugs:
        raise HTTPException(404, f"No drug recommendations found for patient '{patient_id}'")
    return {
        "patient_id": patient_id,
        "count": len(drugs),
        "recommendations": [
            {
                "drug_name":       d.drug_name,
                "target":          d.target,
                "evidence_level":  d.evidence_level,
                "mechanism":       d.mechanism,
                "biomarker":       d.biomarker,
                "biomarker_value": d.biomarker_value,
            }
            for d in drugs
        ],
    }


@router.get("/{patient_id}/interpretation")
def get_interpretation(patient_id: str, db: Session = Depends(get_db)):
    """Get clinical interpretation text for a patient."""
    interp = crud.get_interpretation(db, patient_id)
    if not interp:
        raise HTTPException(404, f"No clinical interpretation found for patient '{patient_id}'")
    return {
        "patient_id":   patient_id,
        "text":         interp.text,
        "summary":      interp.summary,
        "generated_at": interp.generated_at.isoformat() if interp.generated_at else None,
    }


@router.get("/{patient_id}/qc")
def get_qc(patient_id: str, db: Session = Depends(get_db)):
    """Get QC report for a patient's data submission."""
    qc = crud.get_qc_result(db, patient_id)
    if not qc:
        raise HTTPException(404, f"No QC result found for patient '{patient_id}'")
    return {
        "patient_id":    patient_id,
        "qc_passed":     qc.qc_passed,
        "n_genes":       qc.n_genes,
        "outlier_genes": qc.outlier_genes,
        "imputed_cells": qc.imputed_cells,
        "warnings":      qc.warnings,
        "created_at":    qc.created_at.isoformat() if qc.created_at else None,
    }


@router.get("/{patient_id}/summary")
def get_full_summary(patient_id: str, db: Session = Depends(get_db)):
    """Get complete analysis summary for a patient (all dimensions)."""
    # Predictions
    preds = crud.get_predictions_for_patient(db, patient_id)
    latest_pred = preds[0] if preds else None

    # Pathways + risk
    ps = crud.get_pathway_scores(db, patient_id)

    # Drugs
    drugs = crud.get_drug_recommendations(db, patient_id)

    # Interpretation
    interp = crud.get_interpretation(db, patient_id)

    return {
        "patient_id": patient_id,
        "prediction": {
            "label":      latest_pred.label      if latest_pred else None,
            "confidence": latest_pred.confidence if latest_pred else None,
        } if latest_pred else None,
        "risk": {
            "score": ps.risk_score if ps else None,
            "level": ps.risk_level if ps else None,
        },
        "top_pathways": {
            "MAPK": ps.mapk if ps else None,
            "PI3K": ps.pi3k if ps else None,
            "CELL_CYCLE": ps.cell_cycle if ps else None,
        },
        "top_drug": drugs[0].drug_name if drugs else None,
        "drug_count": len(drugs),
        "interpretation_available": interp is not None,
    }
