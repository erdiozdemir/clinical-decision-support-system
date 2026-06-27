"""
Clinical Inference Pipeline — runs all 13 steps for a single patient at API time.

Upload → Validation → QC → Normalization → Feature Engineering →
Pathway Scoring → Risk Score → XGBoost → SHAP → Drug Matching →
Clinical Interpretation → Report → Database
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from src.data.validator import validate_all
from src.data.preprocess import (
    run_qc,
    normalize_expression_inference,
    preprocess_mutation,
)
from src.features.build_features import (
    compute_tmb,
    compute_driver_count,
    build_enriched_feature_matrix,
)
from src.features.pathway_scoring import score_all_pathways, summarize_pathways
from src.features.risk_scoring import compute_risk_score_from_row
from src.models.predict import predict as run_predict
from src.explainability.shap_analysis import (
    explain,
    get_patient_shap_features,
    plot_waterfall,
)
from src.drugs.drug_engine import match_drugs
from src.interpretation.clinical_interpreter import generate_interpretation
from src.report.generate_report import generate_pdf, generate_html

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "data" / "reports"

PIPELINE_STEPS = [
    "validation",
    "quality_control",
    "normalization",
    "mutation_engineering",
    "pathway_scoring",
    "risk_scoring",
    "feature_matrix",
    "prediction",
    "shap_explainability",
    "drug_matching",
    "clinical_interpretation",
    "report_generation",
    "database_storage",
]


def _step_status(name: str, passed: bool, message: str) -> dict:
    return {"step": name, "status": "passed" if passed else "failed", "message": message}


def _dicts_to_dataframes(
    patient_id: str,
    expression: dict[str, float],
    mutations: dict[str, int | float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expr_df = pd.DataFrame([expression], index=[patient_id])
    mut_df = pd.DataFrame([mutations], index=[patient_id])
    return expr_df, mut_df


def run_patient_pipeline(
    patient_id: str,
    expression: dict[str, float] | None = None,
    mutations: dict[str, int | float] | None = None,
    expr_df: pd.DataFrame | None = None,
    mut_df: pd.DataFrame | None = None,
    model=None,
    scaler: StandardScaler | None = None,
    feature_names: list[str] | None = None,
    cancer_type: str | None = None,
    stage: str | None = None,
    db: Session | None = None,
    generate_reports: bool = True,
    version_mode: str = "new",
) -> dict[str, Any]:
    """
    Execute the full 13-step precision oncology pipeline for one patient.

    Provide either (expression + mutations dicts) or (expr_df + mut_df).
    """
    if model is None:
        raise ValueError("Model not loaded")
    if scaler is None:
        raise ValueError("Scaler not loaded — run training pipeline first")
    if not feature_names:
        raise ValueError("Feature names not available")

    steps: list[dict] = []

    # Resolve input DataFrames
    if expr_df is None or mut_df is None:
        if expression is None or mutations is None:
            raise ValueError("Provide expression/mutations dicts or DataFrames")
        expr_df, mut_df = _dicts_to_dataframes(patient_id, expression, mutations)
    else:
        expr_df = expr_df.copy()
        mut_df = mut_df.copy()
        if patient_id not in expr_df.index:
            patient_id = str(expr_df.index[0])

    expr_df = expr_df.loc[[patient_id]]
    mut_df = mut_df.loc[[patient_id]]

    # ── 1. Validation ─────────────────────────────────────────────────────
    validation = validate_all(expr_df, mut_df)
    steps.append(_step_status(
        "validation",
        validation["valid"],
        f"Genes: {validation['summary']['genes_found']} | "
        f"Mutations: {validation['summary']['mutations_found']}",
    ))
    if not validation["valid"]:
        return {
            "patient_id": patient_id,
            "pipeline_complete": False,
            "pipeline_steps": steps,
            "validation": validation,
            "error": "Validation failed",
        }

    # ── 2. Quality Control ────────────────────────────────────────────────
    expr_qc, qc_report = run_qc(expr_df)
    steps.append(_step_status(
        "quality_control",
        qc_report.qc_passed,
        f"QC {'Passed' if qc_report.qc_passed else 'Failed'} | "
        f"Outliers: {len(qc_report.outlier_genes)} | Imputed: {qc_report.imputed_cells}",
    ))

    # ── 3. Normalization ──────────────────────────────────────────────────
    expr_norm = normalize_expression_inference(expr_qc, scaler)
    mut_clean = preprocess_mutation(mut_df)
    steps.append(_step_status(
        "normalization",
        True,
        "log1p → StandardScaler applied",
    ))

    # ── 4. Mutation Engineering ───────────────────────────────────────────
    tmb = compute_tmb(mut_clean)
    driver_count = compute_driver_count(mut_clean)
    tmb_val = float(tmb.iloc[0])
    driver_val = float(driver_count.iloc[0])
    steps.append(_step_status(
        "mutation_engineering",
        True,
        f"TMB={tmb_val:.0f} | Driver mutations={driver_val:.0f}",
    ))

    # ── 5. Pathway Scoring ────────────────────────────────────────────────
    pathway_df = score_all_pathways(expr_norm)
    pathway_scores = pathway_df.loc[patient_id].to_dict()
    steps.append(_step_status(
        "pathway_scoring",
        True,
        f"MAPK={pathway_scores.get('MAPK_score', 0):.2f} | "
        f"PI3K={pathway_scores.get('PI3K_score', 0):.2f}",
    ))

    # ── 6. Molecular Risk Scoring ─────────────────────────────────────────
    tmp_row = expr_norm.loc[patient_id].copy()
    tmp_row["TMB"] = tmb_val
    tmp_row["driver_count"] = driver_val
    risk_score, risk_level = compute_risk_score_from_row(tmp_row, pathway_scores)
    risk_df = pd.DataFrame(
        {"risk_score": [risk_score], "risk_level": [risk_level]},
        index=[patient_id],
    )
    steps.append(_step_status(
        "risk_scoring",
        True,
        f"Risk Score = {risk_score:.1f}/100 ({risk_level})",
    ))

    # ── 7. Feature Matrix ─────────────────────────────────────────────────
    feature_df = build_enriched_feature_matrix(
        expr_norm, mut_clean, pathway_df, risk_df, labels=None
    )
    X = feature_df.drop(columns=["response"], errors="ignore")
    model_row = {feat: float(X.loc[patient_id].get(feat, 0.0)) for feat in feature_names}
    X_model = pd.DataFrame([model_row], columns=feature_names)
    steps.append(_step_status(
        "feature_matrix",
        True,
        f"{len(feature_names)} features assembled",
    ))

    # ── 8. Prediction ─────────────────────────────────────────────────────
    pred_result = run_predict(model, X_model)
    steps.append(_step_status(
        "prediction",
        True,
        f"{pred_result['label']} ({pred_result['confidence']}% confidence)",
    ))

    # ── 9. SHAP Explainability ────────────────────────────────────────────
    shap_plot_path = None
    try:
        shap_vals = explain(model, X_model)
        top_features = get_patient_shap_features(
            shap_vals, feature_names, patient_idx=0, n=10
        )
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        shap_plot_path = plot_waterfall(
            shap_vals, idx=0,
            output_path=REPORTS_DIR / f"shap_{patient_id}.png",
        )
        steps.append(_step_status("shap_explainability", True, "SHAP computed"))
    except Exception as exc:
        top_features = []
        steps.append(_step_status("shap_explainability", False, str(exc)))

    # ── 10. Drug Matching ─────────────────────────────────────────────────
    expr_row = expr_norm.loc[patient_id]
    mut_row = mut_clean.loc[patient_id]
    drug_recs = match_drugs(expr_row, mut_row, pathway_scores, risk_score, risk_level)
    drug_dicts = [d.to_dict() for d in drug_recs]
    steps.append(_step_status(
        "drug_matching",
        True,
        f"{len(drug_recs)} drug(s) recommended",
    ))

    # ── 11. Clinical Interpretation ───────────────────────────────────────
    interpretation = generate_interpretation(
        patient_id=patient_id,
        prediction=pred_result,
        pathway_scores=pathway_scores,
        drug_recommendations=drug_recs,
        risk_score=risk_score,
        risk_level=risk_level,
        shap_top_features=top_features,
        expr_row=expr_row,
        mut_row=mut_row,
        cancer_type=cancer_type or "",
        stage=stage or "",
    )
    steps.append(_step_status(
        "clinical_interpretation",
        True,
        f"{len(interpretation)} chars generated",
    ))

    # ── 12. Report Generation ─────────────────────────────────────────────
    pdf_path = html_path = None
    if generate_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = generate_pdf(
            prediction=pred_result,
            patient_id=patient_id,
            shap_plot_path=shap_plot_path,
            top_features=top_features,
            output=REPORTS_DIR / f"report_{patient_id}.pdf",
        )
        html_path = generate_html(
            prediction=pred_result,
            patient_id=patient_id,
            shap_plot_path=shap_plot_path,
            top_features=top_features,
            output=REPORTS_DIR / f"report_{patient_id}.html",
        )
        steps.append(_step_status("report_generation", True, "HTML + PDF created"))
    else:
        steps.append(_step_status("report_generation", True, "Skipped"))

    # ── 13. Database Storage ──────────────────────────────────────────────
    prediction_id = None
    version_id = None
    version_number = None
    if db is not None:
        try:
            from src.db import crud

            crud.get_or_create_patient(db, patient_id, cancer_type, stage)
            ver = crud.create_patient_version(db, patient_id, stage or "II", mode=version_mode)
            version_id = ver.id
            version_number = ver.version_number

            pred_result["risk_score"] = risk_score
            pred_result["risk_level"] = risk_level
            db_pred = crud.create_prediction(db, patient_id, pred_result, version_id=version_id)
            prediction_id = db_pred.id
            if pdf_path or html_path:
                crud.create_report(
                    db, patient_id, pdf_path=pdf_path, html_path=html_path, version_id=version_id
                )
            crud.save_pathway_scores(
                db, patient_id, pathway_scores, risk_score, risk_level, version_id=version_id
            )
            crud.save_drug_recommendations(db, patient_id, drug_dicts, version_id=version_id)
            crud.save_qc_result(
                db, patient_id, qc_report.to_dict(),
                validation_errors=validation.get("expression", {}).get("errors", []),
                version_id=version_id,
            )
            crud.save_interpretation(
                db, patient_id, interpretation, summary=interpretation[:200], version_id=version_id
            )
            steps.append(_step_status(
                "database_storage",
                True,
                f"Saved v{version_number} to database",
            ))
        except Exception as exc:
            steps.append(_step_status("database_storage", False, str(exc)))
    else:
        steps.append(_step_status("database_storage", True, "Skipped (no session)"))

    return {
        "patient_id": patient_id,
        "pipeline_complete": True,
        "pipeline_steps": steps,
        "validation": validation,
        "qc": qc_report.to_dict(),
        "pathway_scores": summarize_pathways(pathway_scores),
        "pathway_scores_raw": {k: round(v, 4) for k, v in pathway_scores.items()},
        "risk_score": risk_score,
        "risk_level": risk_level,
        "tmb": tmb_val,
        "driver_count": driver_val,
        "prediction": pred_result["prediction"],
        "label": pred_result["label"],
        "confidence": pred_result["confidence"],
        "probabilities": pred_result["probabilities"],
        "top_features": top_features,
        "drugs": drug_dicts,
        "interpretation": interpretation,
        "report_paths": {
            "pdf": pdf_path,
            "html": html_path,
            "shap": shap_plot_path,
        },
        "prediction_id": prediction_id,
        "version_id": version_id,
        "version_number": version_number,
    }
