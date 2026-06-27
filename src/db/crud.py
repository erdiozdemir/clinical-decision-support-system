"""
CRUD operations — patient registry, versioning, predictions, dashboard.
"""
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from . import models


VALID_STAGES = {"I", "II", "III", "IV"}
VALID_CANCER_TYPES = {"LUAD", "BRCA", "COAD", "GBM"}


# ─── Patients ─────────────────────────────────────────────────────────────────

def get_patient(db: Session, patient_id: str) -> Optional[models.Patient]:
    return db.query(models.Patient).filter_by(patient_id=patient_id).first()


def patient_exists(db: Session, patient_id: str) -> bool:
    return get_patient(db, patient_id) is not None


def get_or_create_patient(
    db: Session, patient_id: str, cancer_type: str = None, stage: str = None
) -> models.Patient:
    patient = get_patient(db, patient_id)
    if not patient:
        patient = models.Patient(
            patient_id=patient_id, cancer_type=cancer_type, stage=stage
        )
        db.add(patient)
        db.commit()
        db.refresh(patient)
    elif cancer_type:
        patient.cancer_type = cancer_type
        if stage:
            patient.stage = stage
        db.commit()
        db.refresh(patient)
    return patient


def get_patients(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Patient).order_by(
        models.Patient.created_at.desc()
    ).offset(skip).limit(limit).all()


def delete_patient(db: Session, patient_id: str) -> bool:
    patient = get_patient(db, patient_id)
    if not patient:
        return False
    # Delete child records (SQLite FK order)
    for model in [
        models.Prediction, models.Report, models.PathwayScore,
        models.DrugRecommendation, models.QCResult, models.ClinicalInterpretation,
        models.PatientVersion,
    ]:
        db.query(model).filter_by(patient_id=patient_id).delete(synchronize_session=False)
    db.delete(patient)
    db.commit()
    return True


# ─── Patient Versions ─────────────────────────────────────────────────────────

def get_next_version_number(db: Session, patient_id: str) -> int:
    latest = (
        db.query(func.max(models.PatientVersion.version_number))
        .filter_by(patient_id=patient_id)
        .scalar()
    )
    return (latest or 0) + 1


def create_patient_version(
    db: Session,
    patient_id: str,
    stage: str,
    mode: str = "new",
) -> models.PatientVersion:
    """
    Create or overwrite a patient version.
    mode: 'new' | 'overwrite'
    """
    if mode == "overwrite":
        existing = (
            db.query(models.PatientVersion)
            .filter_by(patient_id=patient_id)
            .order_by(desc(models.PatientVersion.version_number))
            .first()
        )
        if existing:
            existing.stage = stage
            db.commit()
            db.refresh(existing)
            return existing

    version_num = get_next_version_number(db, patient_id)
    ver = models.PatientVersion(
        patient_id=patient_id,
        version_number=version_num,
        stage=stage,
    )
    db.add(ver)
    db.commit()
    db.refresh(ver)
    return ver


def get_patient_versions(db: Session, patient_id: str) -> List[models.PatientVersion]:
    return (
        db.query(models.PatientVersion)
        .filter_by(patient_id=patient_id)
        .order_by(desc(models.PatientVersion.version_number))
        .all()
    )


def get_version(db: Session, version_id: int) -> Optional[models.PatientVersion]:
    return db.query(models.PatientVersion).filter_by(id=version_id).first()


# ─── Predictions ──────────────────────────────────────────────────────────────

def create_prediction(
    db: Session,
    patient_id: str,
    result: dict,
    version_id: int = None,
) -> models.Prediction:
    probs = result.get("probabilities", {})
    pred = models.Prediction(
        patient_id=patient_id,
        version_id=version_id,
        prediction=result["prediction"],
        label=result["label"],
        confidence=result["confidence"],
        prob_responder=probs.get("responder"),
        prob_non_responder=probs.get("non_responder"),
        risk_score=result.get("risk_score"),
        risk_level=result.get("risk_level"),
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)
    return pred


def get_predictions_for_patient(db: Session, patient_id: str):
    return (
        db.query(models.Prediction)
        .filter_by(patient_id=patient_id)
        .order_by(models.Prediction.created_at.desc())
        .all()
    )


def get_prediction_for_version(db: Session, version_id: int):
    return (
        db.query(models.Prediction)
        .filter_by(version_id=version_id)
        .order_by(models.Prediction.created_at.desc())
        .first()
    )


def get_pathway_scores_for_version(db: Session, version_id: int):
    return (
        db.query(models.PathwayScore)
        .filter_by(version_id=version_id)
        .order_by(models.PathwayScore.created_at.desc())
        .first()
    )


def get_drug_recommendations_for_version(db: Session, version_id: int):
    return (
        db.query(models.DrugRecommendation)
        .filter_by(version_id=version_id)
        .order_by(models.DrugRecommendation.evidence_level)
        .all()
    )


def get_all_predictions(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Prediction).order_by(
        models.Prediction.created_at.desc()
    ).offset(skip).limit(limit).all()


# ─── Reports ──────────────────────────────────────────────────────────────────

def create_report(
    db: Session,
    patient_id: str,
    pdf_path: str = None,
    html_path: str = None,
    version_id: int = None,
) -> models.Report:
    report = models.Report(
        patient_id=patient_id,
        version_id=version_id,
        pdf_path=pdf_path,
        html_path=html_path,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def get_reports_for_patient(db: Session, patient_id: str):
    return (
        db.query(models.Report)
        .filter_by(patient_id=patient_id)
        .order_by(models.Report.created_at.desc())
        .all()
    )


def get_latest_report(db: Session, patient_id: str) -> Optional[models.Report]:
    return (
        db.query(models.Report)
        .filter_by(patient_id=patient_id)
        .order_by(models.Report.created_at.desc())
        .first()
    )


# ─── Pathway Scores ───────────────────────────────────────────────────────────

def save_pathway_scores(
    db: Session,
    patient_id: str,
    pathway_scores: dict,
    risk_score: float,
    risk_level: str,
    version_id: int = None,
) -> models.PathwayScore:
    ps = models.PathwayScore(
        patient_id=patient_id,
        version_id=version_id,
        mapk=pathway_scores.get("MAPK_score"),
        pi3k=pathway_scores.get("PI3K_score"),
        cell_cycle=pathway_scores.get("CELL_CYCLE_score"),
        p53=pathway_scores.get("P53_score"),
        her2=pathway_scores.get("HER2_score"),
        wnt=pathway_scores.get("WNT_score"),
        vegf=pathway_scores.get("VEGF_score"),
        alk=pathway_scores.get("ALK_score"),
        risk_score=risk_score,
        risk_level=risk_level,
    )
    db.add(ps)
    db.commit()
    db.refresh(ps)
    return ps


def get_pathway_scores(db: Session, patient_id: str) -> Optional[models.PathwayScore]:
    return (
        db.query(models.PathwayScore)
        .filter_by(patient_id=patient_id)
        .order_by(models.PathwayScore.created_at.desc())
        .first()
    )


# ─── Drug Recommendations ─────────────────────────────────────────────────────

def save_drug_recommendations(
    db: Session,
    patient_id: str,
    drug_list: List[dict],
    version_id: int = None,
) -> List[models.DrugRecommendation]:
    saved = []
    for d in drug_list:
        rec = models.DrugRecommendation(
            patient_id=patient_id,
            version_id=version_id,
            drug_name=d.get("drug_name", ""),
            target=d.get("target"),
            evidence_level=d.get("evidence_level"),
            mechanism=d.get("mechanism"),
            biomarker=d.get("biomarker"),
            biomarker_value=d.get("biomarker_value"),
        )
        db.add(rec)
        saved.append(rec)
    db.commit()
    return saved


def get_drug_recommendations(db: Session, patient_id: str):
    return (
        db.query(models.DrugRecommendation)
        .filter_by(patient_id=patient_id)
        .order_by(models.DrugRecommendation.evidence_level)
        .all()
    )


# ─── QC Results ───────────────────────────────────────────────────────────────

def save_qc_result(
    db: Session,
    patient_id: str,
    qc_report: dict,
    validation_errors: list = None,
    version_id: int = None,
) -> models.QCResult:
    qc = models.QCResult(
        patient_id=patient_id,
        version_id=version_id,
        qc_passed=qc_report.get("qc_passed", True),
        n_genes=qc_report.get("n_genes"),
        outlier_genes=qc_report.get("outlier_genes", []),
        imputed_cells=qc_report.get("imputed_cells", 0),
        warnings=qc_report.get("warnings", []),
        validation_errors=validation_errors or [],
    )
    db.add(qc)
    db.commit()
    db.refresh(qc)
    return qc


def get_qc_result(db: Session, patient_id: str) -> Optional[models.QCResult]:
    return (
        db.query(models.QCResult)
        .filter_by(patient_id=patient_id)
        .order_by(models.QCResult.created_at.desc())
        .first()
    )


# ─── Clinical Interpretations ────────────────────────────────────────────────

def save_interpretation(
    db: Session,
    patient_id: str,
    text: str,
    summary: str = None,
    version_id: int = None,
) -> models.ClinicalInterpretation:
    interp = models.ClinicalInterpretation(
        patient_id=patient_id,
        version_id=version_id,
        text=text,
        summary=summary,
    )
    db.add(interp)
    db.commit()
    db.refresh(interp)
    return interp


def get_interpretation(
    db: Session, patient_id: str
) -> Optional[models.ClinicalInterpretation]:
    return (
        db.query(models.ClinicalInterpretation)
        .filter_by(patient_id=patient_id)
        .order_by(models.ClinicalInterpretation.generated_at.desc())
        .first()
    )


# ─── Enriched queries (V2/V3) ────────────────────────────────────────────────

def get_patient_registry(db: Session) -> List[Dict[str, Any]]:
    """Patient list with latest version + prediction for UI."""
    patients = get_patients(db, limit=500)
    registry = []
    for p in patients:
        versions = get_patient_versions(db, p.patient_id)
        latest_ver = versions[0] if versions else None
        latest_pred = get_predictions_for_patient(db, p.patient_id)
        pred = latest_pred[0] if latest_pred else None
        registry.append({
            "patient_id": p.patient_id,
            "cancer_type": p.cancer_type,
            "stage": latest_ver.stage if latest_ver else p.stage,
            "version_count": len(versions),
            "latest_version": latest_ver.version_number if latest_ver else None,
            "prediction": pred.label if pred else None,
            "confidence": pred.confidence if pred else None,
            "risk_score": pred.risk_score if pred else None,
            "risk_level": pred.risk_level if pred else None,
            "created_at": p.created_at.isoformat() if p.created_at else None,
        })
    return registry


def get_patient_history(db: Session, patient_id: str) -> Dict[str, Any]:
    """Timeline of all versions with predictions."""
    patient = get_patient(db, patient_id)
    if not patient:
        return None

    versions = get_patient_versions(db, patient_id)
    timeline = []
    for ver in reversed(versions):  # chronological
        pred = get_prediction_for_version(db, ver.id)
        pathways = get_pathway_scores_for_version(db, ver.id)
        drug_recs = get_drug_recommendations_for_version(db, ver.id)
        prob_responder = pred.prob_responder if pred else None
        prob_non_responder = pred.prob_non_responder if pred else None
        if pred and (prob_responder is None or prob_non_responder is None):
            if pred.prediction == 1:
                prob_responder = pred.confidence
                prob_non_responder = round(100 - pred.confidence, 2)
            else:
                prob_non_responder = pred.confidence
                prob_responder = round(100 - pred.confidence, 2)
        biomarker_seen = set()
        biomarkers = []
        for rec in drug_recs:
            if not rec.biomarker or rec.biomarker in biomarker_seen:
                continue
            biomarker_seen.add(rec.biomarker)
            biomarkers.append({
                "name": rec.biomarker,
                "value": rec.biomarker_value,
                "drug": rec.drug_name,
                "evidence": rec.evidence_level,
            })

        timeline.append({
            "version_id": ver.id,
            "version_number": ver.version_number,
            "stage": ver.stage,
            "date": ver.created_at.isoformat() if ver.created_at else None,
            "year": ver.created_at.year if ver.created_at else None,
            "prediction": pred.label if pred else None,
            "confidence": pred.confidence if pred else None,
            "risk_score": pred.risk_score if pred else None,
            "risk_level": pred.risk_level if pred else None,
            "prob_responder": prob_responder,
            "prob_non_responder": prob_non_responder,
            "biomarkers": biomarkers[:6],
            "pathways": {
                "MAPK": pathways.mapk if pathways else None,
                "PI3K": pathways.pi3k if pathways else None,
                "P53": pathways.p53 if pathways else None,
                "HER2": pathways.her2 if pathways else None,
                "VEGF": pathways.vegf if pathways else None,
                "ALK": pathways.alk if pathways else None,
            },
        })

    return {
        "patient_id": patient_id,
        "cancer_type": patient.cancer_type,
        "version_count": len(versions),
        "timeline": timeline,
    }


def get_dashboard_stats(db: Session) -> Dict[str, Any]:
    """V3 overview statistics."""
    total_patients = db.query(func.count(models.Patient.id)).scalar() or 0
    preds = db.query(models.Prediction).all()

    responders = sum(1 for p in preds if p.prediction == 1)
    non_responders = sum(1 for p in preds if p.prediction == 0)

    risk_scores = [p.risk_score for p in preds if p.risk_score is not None]
    avg_risk = round(sum(risk_scores) / len(risk_scores), 1) if risk_scores else 0

    cancer_counts: Dict[str, int] = {}
    for p in get_patients(db, limit=1000):
        ct = p.cancer_type or "Unknown"
        cancer_counts[ct] = cancer_counts.get(ct, 0) + 1

    stage_counts: Dict[str, int] = {}
    for ver in db.query(models.PatientVersion).all():
        st = f"Stage {ver.stage}" if ver.stage else "Unknown"
        stage_counts[st] = stage_counts.get(st, 0) + 1

    drug_counts: Dict[str, int] = {}
    for d in db.query(models.DrugRecommendation).all():
        drug_counts[d.drug_name] = drug_counts.get(d.drug_name, 0) + 1
    top_drugs = sorted(drug_counts.items(), key=lambda x: -x[1])[:10]

    mutation_counts: Dict[str, int] = {}
    for mut_col in ["TP53_mut", "EGFR_mut", "KRAS_mut", "BRAF_mut", "BRCA1_mut"]:
        mutation_counts[mut_col] = mutation_counts.get(mut_col, 0)

    return {
        "total_patients": total_patients,
        "total_predictions": len(preds),
        "responders": responders,
        "non_responders": non_responders,
        "average_risk": avg_risk,
        "cancer_distribution": cancer_counts,
        "stage_distribution": stage_counts,
        "top_drugs": [{"drug": k, "count": v} for k, v in top_drugs],
        "mutation_frequency": mutation_counts,
    }
