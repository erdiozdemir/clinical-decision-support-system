"""
FastAPI application — Clinical Decision Support System API.
"""
import sys
import json
import joblib
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.db.database import create_tables
from api.routes import predict as predict_router
from api.routes import report as report_router
from api.routes import patients as patients_router
from api.routes import analysis as analysis_router
from api.routes import analyze as analyze_router
from api.routes import validate as validate_router
from api.routes import dashboard as dashboard_router
from api.routes.predict import set_model
from api.routes.analyze import set_pipeline_context

MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"


def _bootstrap_scaler():
    """Fit and save scaler from sample data if missing (train/serve alignment)."""
    expr_path = RAW_DIR / "expression_sample.csv"
    if not expr_path.exists():
        return None
    from src.data.load_data import load_expression
    from src.data.preprocess import run_qc, normalize_expression_full

    expr_qc, _ = run_qc(load_expression(expr_path))
    _, scaler = normalize_expression_full(expr_qc)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[OK] Scaler bootstrapped from sample data -> {SCALER_PATH.name}")
    return scaler


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model + tables. Shutdown: cleanup."""
    create_tables()

    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else _bootstrap_scaler()

        # Load feature names from saved feature matrix
        feature_matrix_path = PROCESSED_DIR / "feature_matrix.csv"
        top_features = []
        feature_names = []

        if feature_matrix_path.exists():
            import pandas as pd
            df = pd.read_csv(feature_matrix_path, index_col=0)
            feature_names = [c for c in df.columns if c != "response"]

        tf_path = PROCESSED_DIR / "top_features.json"
        if tf_path.exists():
            with open(tf_path) as f:
                top_features = json.load(f)

        set_model(model, feature_names, top_features)
        if scaler is not None:
            set_pipeline_context(model, scaler, feature_names)
            print(f"[OK] Model loaded: {MODEL_PATH} ({len(feature_names)} features)")
            print(f"[OK] Scaler loaded: {SCALER_PATH}")
        else:
            print("[WARN] Model loaded but scaler.pkl missing — /analyze unavailable")
    else:
        print("[WARN] model.pkl not found. Run 'python src/pipeline.py' first.")

    yield


app = FastAPI(
    title="Clinical Decision Support System",
    description=(
        "AI-powered precision oncology platform. "
        "13-step pipeline: Validation > QC > Normalization > Pathway Scoring > "
        "Risk Stratification > XGBoost > SHAP > Drug Matching > Clinical Report."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(predict_router.router)
app.include_router(analyze_router.router)
app.include_router(validate_router.router)
app.include_router(dashboard_router.router)
app.include_router(report_router.router)
app.include_router(patients_router.router)
app.include_router(analysis_router.router)


@app.get("/health", tags=["Health"])
def health():
    model_ready = MODEL_PATH.exists()
    scaler_ready = SCALER_PATH.exists()
    return {
        "status": "healthy" if model_ready and scaler_ready else "degraded",
        "model_loaded": model_ready,
        "scaler_loaded": scaler_ready,
        "pipeline_ready": model_ready and scaler_ready,
        "db": "connected",
    }


@app.get("/model/info", tags=["Model"])
def model_info():
    from api.routes.predict import _model, _feature_names, _top_features_cache
    if _model is None:
        return {"status": "model not loaded"}

    metrics = {}
    metrics_path = PROCESSED_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    return {
        "version": "2.0.0",
        "algorithm": "XGBoost Classifier",
        "pipeline_steps": 13,
        "feature_count": len(_feature_names),
        "top_features": _top_features_cache[:10],
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "roc_auc": metrics.get("roc_auc"),
        },
    }


# Frontend SPA — must be mounted last (serves index.html for unmatched paths)
FRONTEND_DIR = ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
