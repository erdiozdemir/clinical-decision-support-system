"""Pydantic schemas for request/response validation."""
from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any
from datetime import datetime


# ─── Predict ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    patient_id: str = Field(..., example="P001", description="Unique patient identifier")
    features: Dict[str, float] = Field(
        ...,
        example={
            "EGFR": 5.64, "TP53": 2.31, "KRAS": 3.31,
            "EGFR_mut": 0, "TP53_mut": 1, "KRAS_mut": 1,
        },
        description="Gene expression and mutation feature values",
    )
    cancer_type: Optional[str] = Field(None, example="LUAD")
    stage: Optional[str] = Field(None, example="II")

    class Config:
        json_schema_extra = {
            "example": {
                "patient_id": "P001",
                "features": {"EGFR": 5.64, "TP53": -0.23, "KRAS": 1.2, "EGFR_mut": 0, "TP53_mut": 1},
                "cancer_type": "LUAD",
                "stage": "II",
            }
        }


class ProbabilityBreakdown(BaseModel):
    non_responder: float
    responder: float


class PredictResponse(BaseModel):
    patient_id: str
    prediction: int
    label: str
    confidence: float
    probabilities: ProbabilityBreakdown
    top_features: Optional[List[Dict[str, Any]]] = None
    prediction_id: Optional[int] = None


# ─── Full Pipeline Analyze ─────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    patient_id: str = Field(..., example="P001")
    expression: Dict[str, float] = Field(
        ...,
        description="Raw gene expression values (pre-normalization)",
    )
    mutations: Dict[str, int] = Field(
        ...,
        description="Binary mutation flags (0/1)",
    )
    cancer_type: Optional[str] = Field(None, example="LUAD")
    stage: Optional[str] = Field(None, example="II")
    version_mode: Optional[str] = Field("new", description="new | overwrite")


class PipelineStepOut(BaseModel):
    step: str
    status: str
    message: str


class AnalyzeResponse(BaseModel):
    patient_id: str
    pipeline_complete: bool
    pipeline_steps: List[PipelineStepOut]
    validation: Dict[str, Any]
    qc: Dict[str, Any]
    pathway_scores: Dict[str, Any]
    pathway_scores_raw: Dict[str, float]
    risk_score: float
    risk_level: str
    tmb: float
    driver_count: float
    prediction: int
    label: str
    confidence: float
    probabilities: ProbabilityBreakdown
    top_features: List[Dict[str, Any]]
    drugs: List[Dict[str, Any]]
    interpretation: str
    report_paths: Dict[str, Optional[str]]
    prediction_id: Optional[int] = None
    version_id: Optional[int] = None
    version_number: Optional[int] = None


# ─── Report ────────────────────────────────────────────────────────────────────

class ReportRequest(BaseModel):
    patient_id: str
    prediction_id: Optional[int] = None
    format: str = Field("pdf", pattern="^(pdf|html|both)$")


# ─── Patient ───────────────────────────────────────────────────────────────────

class PatientOut(BaseModel):
    id: int
    patient_id: str
    cancer_type: Optional[str]
    stage: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class PredictionOut(BaseModel):
    id: int
    patient_id: str
    prediction: int
    label: str
    confidence: float
    prob_responder: Optional[float]
    prob_non_responder: Optional[float]
    created_at: datetime

    class Config:
        from_attributes = True


# ─── Model Info ────────────────────────────────────────────────────────────────

class ModelInfoResponse(BaseModel):
    version: str
    algorithm: str
    feature_count: int
    top_features: List[Dict[str, Any]]
    metrics: Optional[Dict[str, Any]] = None
