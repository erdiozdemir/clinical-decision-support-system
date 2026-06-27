"""Report generation route — /report/pdf and /report/html."""
import sys
import json
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from api.schemas import ReportRequest
from src.report.generate_report import generate_pdf, generate_html
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/report", tags=["Reports"])

REPORTS_DIR = ROOT / "data" / "reports"
PROCESSED_DIR = ROOT / "data" / "processed"


@router.post("/pdf")
def get_pdf_report(req: ReportRequest, db: Session = Depends(get_db)):
    """Generate and return a downloadable PDF report."""
    preds = crud.get_predictions_for_patient(db, req.patient_id)
    if not preds:
        raise HTTPException(404, f"No predictions found for patient {req.patient_id}")

    pred = preds[0]
    prediction_dict = {
        "prediction": pred.prediction,
        "label": pred.label,
        "confidence": pred.confidence,
        "probabilities": {
            "responder": pred.prob_responder,
            "non_responder": pred.prob_non_responder,
        },
    }

    # Top features from cached JSON if available
    top_features = None
    tf_path = PROCESSED_DIR / "top_features.json"
    if tf_path.exists():
        with open(tf_path) as f:
            top_features = json.load(f)

    shap_plot = PROCESSED_DIR / "shap_waterfall.png"
    if not shap_plot.exists():
        shap_plot = PROCESSED_DIR / "shap_summary.png"

    output_path = REPORTS_DIR / f"report_{req.patient_id}.pdf"
    pdf_path = generate_pdf(
        prediction=prediction_dict,
        patient_id=req.patient_id,
        shap_plot_path=str(shap_plot) if shap_plot.exists() else None,
        top_features=top_features,
        output=output_path,
    )

    crud.create_report(db, req.patient_id, pdf_path=pdf_path)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"clinical_report_{req.patient_id}.pdf",
    )


@router.post("/html")
def get_html_report(req: ReportRequest, db: Session = Depends(get_db)):
    """Generate and return an HTML report."""
    preds = crud.get_predictions_for_patient(db, req.patient_id)
    if not preds:
        raise HTTPException(404, f"No predictions found for patient {req.patient_id}")

    pred = preds[0]
    prediction_dict = {
        "prediction": pred.prediction,
        "label": pred.label,
        "confidence": pred.confidence,
        "probabilities": {
            "responder": pred.prob_responder,
            "non_responder": pred.prob_non_responder,
        },
    }

    top_features = None
    tf_path = PROCESSED_DIR / "top_features.json"
    if tf_path.exists():
        with open(tf_path) as f:
            top_features = json.load(f)

    shap_plot = PROCESSED_DIR / "shap_summary.png"
    output_path = REPORTS_DIR / f"report_{req.patient_id}.html"
    html_path = generate_html(
        prediction=prediction_dict,
        patient_id=req.patient_id,
        shap_plot_path=str(shap_plot) if shap_plot.exists() else None,
        top_features=top_features,
        output=output_path,
    )

    crud.create_report(db, req.patient_id, html_path=html_path)
    return FileResponse(html_path, media_type="text/html")
