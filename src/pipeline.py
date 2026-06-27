"""
Master Pipeline — 13-Step Precision Oncology Pipeline.

Steps:
 [1/13] File Validation
 [2/13] Quality Control
 [3/13] Normalization (log1p + StandardScaler)
 [4/13] Mutation Engineering (TMB, driver_count)
 [5/13] Pathway Activity Scoring
 [6/13] Molecular Risk Scoring
 [7/13] Enriched Feature Matrix
 [8/13] XGBoost Training
 [9/13] SHAP Explainability
[10/13] Drug Matching
[11/13] Clinical Interpretation
[12/13] Report Generation (HTML + PDF)
[13/13] Database Storage
"""
import sys
import json
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_data import load_all
from src.data.validator import validate_all
from src.data.preprocess import run_qc, normalize_expression_full, preprocess_mutation
from src.features.build_features import (
    compute_tmb, compute_driver_count, build_enriched_feature_matrix, build_feature_matrix
)
from src.features.pathway_scoring import score_all_pathways
from src.features.risk_scoring import compute_all_risk_scores
from src.models.train import train_model, save_model, save_metrics
from src.models.predict import predict
from src.explainability.shap_analysis import explain, plot_summary, plot_bar, get_top_features
from src.drugs.drug_engine import match_drugs, format_drug_summary
from src.interpretation.clinical_interpreter import generate_interpretation
from src.report.generate_report import generate_pdf, generate_html

RAW_DIR       = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR   = ROOT / "data" / "reports"
MODEL_PATH    = ROOT / "model.pkl"
SCALER_PATH   = ROOT / "scaler.pkl"

for d in [PROCESSED_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def _step(n: int, total: int, msg: str):
    print(f"[{n}/{total}] {msg}...")


def run(
    expr_path: Path = RAW_DIR / "expression_sample.csv",
    mut_path:  Path = RAW_DIR / "mutation_sample.csv",
    labels_path: Path = RAW_DIR / "labels_sample.csv",
):
    TOTAL = 13
    print("\n" + "=" * 65)
    print("  CLINICAL DECISION SUPPORT SYSTEM - 13-STEP PIPELINE")
    print("=" * 65 + "\n")

    # ── 1/13: Validation ─────────────────────────────────────────────
    _step(1, TOTAL, "File Validation")
    expr_raw, mut_raw, labels = load_all(expr_path, mut_path, labels_path)
    validation = validate_all(expr_raw, mut_raw)
    with open(PROCESSED_DIR / "validation_report.json", "w") as f:
        json.dump(validation, f, indent=2)
    status = "PASSED" if validation["valid"] else "FAILED (warnings present)"
    print(f"      Validation {status}")
    print(f"      Genes: {validation['summary']['genes_found']} | "
          f"Mutations: {validation['summary']['mutations_found']} | "
          f"Errors: {validation['summary']['total_errors']}")

    # ── 2/13: Quality Control ─────────────────────────────────────────
    _step(2, TOTAL, "Quality Control (z-score + IQR outlier detection)")
    expr_qc, qc_report = run_qc(expr_raw)
    with open(PROCESSED_DIR / "qc_report.json", "w") as f:
        json.dump(qc_report.to_dict(), f, indent=2)
    print(f"      QC {'PASSED' if qc_report.qc_passed else 'FAILED'} | "
          f"Outlier genes: {len(qc_report.outlier_genes)} | "
          f"Imputed cells: {qc_report.imputed_cells}")

    # ── 3/13: Normalization ───────────────────────────────────────────
    _step(3, TOTAL, "Normalization (log1p -> StandardScaler)")
    expr_norm, scaler = normalize_expression_full(expr_qc)
    joblib.dump(scaler, SCALER_PATH)
    expr_norm.to_csv(PROCESSED_DIR / "expression_normalized.csv")
    mut_clean = preprocess_mutation(mut_raw)
    print(f"      Normalized expression: {expr_norm.shape} | Scaler saved")

    # ── 4/13: Mutation Engineering ────────────────────────────────────
    _step(4, TOTAL, "Mutation Engineering (TMB, driver_count)")
    tmb          = compute_tmb(mut_clean)
    driver_count = compute_driver_count(mut_clean)
    print(f"      Mean TMB: {tmb.mean():.2f} | "
          f"Mean driver mutations: {driver_count.mean():.2f}")

    # ── 5/13: Pathway Scoring ─────────────────────────────────────────
    _step(5, TOTAL, "Pathway Activity Scoring (MAPK, PI3K, CellCycle, P53, HER2, WNT, VEGF, ALK)")
    pathway_df = score_all_pathways(expr_norm)
    pathway_df.to_csv(PROCESSED_DIR / "pathway_scores.csv")
    top_pathway = pathway_df.mean().idxmax()
    print(f"      Pathways computed: {len(pathway_df.columns)} | "
          f"Most active: {top_pathway} ({pathway_df[top_pathway].mean():.3f})")

    # ── 6/13: Molecular Risk Scoring ──────────────────────────────────
    _step(6, TOTAL, "Molecular Risk Scoring")
    # Build temp df with TMB, driver_count, MYC for risk calculation
    tmp_df = expr_norm.copy()
    tmp_df["TMB"] = tmb
    tmp_df["driver_count"] = driver_count
    risk_df = compute_all_risk_scores(tmp_df, pathway_df)
    risk_df.to_csv(PROCESSED_DIR / "risk_scores.csv")
    print(f"      Risk distribution: "
          f"HIGH={( risk_df['risk_level']=='HIGH').sum()} | "
          f"MED={( risk_df['risk_level']=='MEDIUM').sum()} | "
          f"LOW={( risk_df['risk_level']=='LOW').sum()}")

    # ── 7/13: Enriched Feature Matrix ────────────────────────────────
    _step(7, TOTAL, "Building Enriched Feature Matrix")
    df = build_enriched_feature_matrix(expr_norm, mut_clean, pathway_df, risk_df, labels)
    df.to_csv(PROCESSED_DIR / "feature_matrix.csv")
    n_features = len([c for c in df.columns if c != "response"])
    print(f"      Feature matrix: {df.shape} | Features: {n_features}")
    print(f"      Sample features: {list(df.columns[:6])}...")

    # ── 8/13: XGBoost Training ───────────────────────────────────────
    _step(8, TOTAL, "Training XGBoost Model")
    model, X_test, y_test, metrics = train_model(df)
    print(f"      Accuracy: {metrics['accuracy']:.4f} | AUC: {metrics['roc_auc']:.4f}")
    save_model(model, MODEL_PATH)
    save_metrics(metrics, PROCESSED_DIR / "metrics.json")

    # ── 9/13: SHAP Explainability ─────────────────────────────────────
    _step(9, TOTAL, "SHAP Explainability (TreeExplainer)")
    X_all = df.drop(columns=["response"])
    shap_values = explain(model, X_all)
    plot_summary(shap_values, X_all, PROCESSED_DIR / "shap_summary.png")
    plot_bar(shap_values, PROCESSED_DIR / "shap_bar.png")
    top_features = get_top_features(shap_values, list(X_all.columns), n=10)
    with open(PROCESSED_DIR / "top_features.json", "w") as f:
        json.dump(top_features, f, indent=2)
    print(f"      Top biomarker: {top_features[0]['feature']} "
          f"(SHAP={top_features[0]['importance']:.4f})")

    # ── 10/13: Drug Matching (sample on first patient) ────────────────
    _step(10, TOTAL, "Drug Matching Engine")
    first_patient = df.index[0]
    expr_row = expr_norm.loc[first_patient]
    mut_row  = mut_clean.loc[first_patient]
    p_scores = pathway_df.loc[first_patient].to_dict()
    r_score  = float(risk_df.loc[first_patient, "risk_score"])
    r_level  = str(risk_df.loc[first_patient, "risk_level"])

    pred_result = predict(model, X_all.loc[[first_patient]])
    drug_recs   = match_drugs(expr_row, mut_row, p_scores, r_score, r_level)

    drug_dicts = [d.to_dict() for d in drug_recs]
    with open(PROCESSED_DIR / "drug_recommendations.json", "w") as f:
        json.dump(drug_dicts, f, indent=2)
    print(f"      Drugs matched for {first_patient}: {len(drug_recs)} | "
          f"Top: {drug_recs[0].drug_name if drug_recs else 'None'}")

    # ── 11/13: Clinical Interpretation ───────────────────────────────
    _step(11, TOTAL, "Clinical Interpretation Generator")
    interpretation = generate_interpretation(
        patient_id=first_patient,
        prediction=pred_result,
        pathway_scores=p_scores,
        drug_recommendations=drug_recs,
        risk_score=r_score,
        risk_level=r_level,
        shap_top_features=top_features,
        expr_row=expr_row,
        mut_row=mut_row,
    )
    with open(PROCESSED_DIR / "clinical_interpretation.txt", "w", encoding="utf-8") as f:
        f.write(interpretation)
    print(f"      Interpretation generated ({len(interpretation)} chars)")

    # ── 12/13: Report Generation ──────────────────────────────────────
    _step(12, TOTAL, "Generating HTML + PDF Reports")
    shap_plot = str(PROCESSED_DIR / "shap_summary.png")
    pdf_path = generate_pdf(
        prediction=pred_result,
        patient_id=first_patient,
        shap_plot_path=shap_plot,
        top_features=top_features,
        output=REPORTS_DIR / f"report_{first_patient}.pdf",
    )
    html_path = generate_html(
        prediction=pred_result,
        patient_id=first_patient,
        shap_plot_path=shap_plot,
        top_features=top_features,
        output=REPORTS_DIR / f"report_{first_patient}.html",
    )
    print(f"      PDF -> {Path(pdf_path).name}")
    print(f"      HTML -> {Path(html_path).name}")

    # ── 13/13: Database Storage ───────────────────────────────────────
    _step(13, TOTAL, "Saving to Database")
    try:
        from src.db.database import create_tables, SessionLocal
        from src.db import crud
        create_tables()
        db = SessionLocal()
        crud.get_or_create_patient(db, first_patient)
        crud.create_prediction(db, first_patient, pred_result)
        crud.create_report(db, first_patient, pdf_path=pdf_path, html_path=html_path)
        try:
            crud.save_pathway_scores(db, first_patient, p_scores, r_score, r_level)
            crud.save_drug_recommendations(db, first_patient, drug_dicts)
        except AttributeError:
            pass  # Extended CRUD not yet migrated
        db.close()
        print("      Saved to clinical.db")
    except Exception as e:
        print(f"      DB save skipped: {e}")

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE - 13/13 Steps")
    print(f"  Model     -> {MODEL_PATH.name}")
    print(f"  Features  -> {n_features} total")
    print(f"  Acc/AUC   -> {metrics['accuracy']:.3f} / {metrics['roc_auc']:.3f}")
    print(f"  Top drug  -> {drug_recs[0].drug_name if drug_recs else 'N/A'}")
    print(f"  Risk      -> {r_level} ({r_score:.1f}/100)")
    print(f"  Report    -> {REPORTS_DIR.name}/report_{first_patient}.html")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    run()
