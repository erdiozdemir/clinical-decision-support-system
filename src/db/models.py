"""
SQLAlchemy ORM models — V2/V3 patient versioning schema.

Tables:
  patients              — patient registry (cancer type only)
  patient_versions      — stage + version history per patient
  predictions           — linked to version
  reports               — linked to version
  pathway_scores        — linked to version
  drug_recommendations  — linked to version
  qc_results            — linked to version
  clinical_interpretations — linked to version
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, ForeignKey, Text, Boolean, JSON
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    pass


class Patient(Base):
    __tablename__ = "patients"

    id          = Column(Integer, primary_key=True, index=True)
    patient_id  = Column(String(64), unique=True, index=True, nullable=False)
    cancer_type = Column(String(64), nullable=True)
    stage       = Column(String(16), nullable=True)  # legacy — use version.stage
    created_at  = Column(DateTime, default=datetime.utcnow)

    versions                 = relationship("PatientVersion", back_populates="patient", cascade="all, delete-orphan")
    predictions              = relationship("Prediction", back_populates="patient")
    reports                  = relationship("Report", back_populates="patient")
    pathway_scores           = relationship("PathwayScore", back_populates="patient")
    drug_recommendations     = relationship("DrugRecommendation", back_populates="patient")
    qc_results               = relationship("QCResult", back_populates="patient")
    clinical_interpretations = relationship("ClinicalInterpretation", back_populates="patient")


class PatientVersion(Base):
    """One analysis snapshot — enables Stage II vs Stage IV comparison."""
    __tablename__ = "patient_versions"

    id             = Column(Integer, primary_key=True, index=True)
    patient_id     = Column(String(64), ForeignKey("patients.patient_id"), nullable=False, index=True)
    version_number = Column(Integer, nullable=False, default=1)
    stage          = Column(String(16), nullable=True)
    created_at     = Column(DateTime, default=datetime.utcnow)

    patient          = relationship("Patient", back_populates="versions")
    predictions      = relationship("Prediction", back_populates="version")
    reports          = relationship("Report", back_populates="version")
    pathway_scores   = relationship("PathwayScore", back_populates="version")
    drug_recs        = relationship("DrugRecommendation", back_populates="version")
    qc_results       = relationship("QCResult", back_populates="version")
    interpretations  = relationship("ClinicalInterpretation", back_populates="version")


class Prediction(Base):
    __tablename__ = "predictions"

    id                 = Column(Integer, primary_key=True, index=True)
    patient_id         = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id         = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    prediction         = Column(Integer, nullable=False)
    label              = Column(String(32), nullable=False)
    confidence         = Column(Float, nullable=False)
    prob_responder     = Column(Float, nullable=True)
    prob_non_responder = Column(Float, nullable=True)
    risk_score         = Column(Float, nullable=True)
    risk_level         = Column(String(16), nullable=True)
    model_version      = Column(String(32), default="2.0.0")
    created_at         = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="predictions")
    version = relationship("PatientVersion", back_populates="predictions")


class Report(Base):
    __tablename__ = "reports"

    id         = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    pdf_path   = Column(String(512), nullable=True)
    html_path  = Column(String(512), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="reports")
    version = relationship("PatientVersion", back_populates="reports")


class PathwayScore(Base):
    __tablename__ = "pathway_scores"

    id          = Column(Integer, primary_key=True, index=True)
    patient_id  = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id  = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    mapk        = Column(Float, nullable=True)
    pi3k        = Column(Float, nullable=True)
    cell_cycle  = Column(Float, nullable=True)
    p53         = Column(Float, nullable=True)
    her2        = Column(Float, nullable=True)
    wnt         = Column(Float, nullable=True)
    vegf        = Column(Float, nullable=True)
    alk         = Column(Float, nullable=True)
    risk_score  = Column(Float, nullable=True)
    risk_level  = Column(String(16), nullable=True)
    created_at  = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="pathway_scores")
    version = relationship("PatientVersion", back_populates="pathway_scores")


class DrugRecommendation(Base):
    __tablename__ = "drug_recommendations"

    id              = Column(Integer, primary_key=True, index=True)
    patient_id      = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id      = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    drug_name       = Column(String(128), nullable=False)
    target          = Column(String(128), nullable=True)
    evidence_level  = Column(String(4), nullable=True)
    mechanism       = Column(Text, nullable=True)
    biomarker       = Column(String(64), nullable=True)
    biomarker_value = Column(Float, nullable=True)
    created_at      = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="drug_recommendations")
    version = relationship("PatientVersion", back_populates="drug_recs")


class QCResult(Base):
    __tablename__ = "qc_results"

    id                = Column(Integer, primary_key=True, index=True)
    patient_id        = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id        = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    qc_passed         = Column(Boolean, default=True)
    n_genes           = Column(Integer, nullable=True)
    n_mutations       = Column(Integer, nullable=True)
    outlier_genes     = Column(JSON, nullable=True)
    imputed_cells     = Column(Integer, default=0)
    warnings          = Column(JSON, nullable=True)
    validation_errors = Column(JSON, nullable=True)
    created_at        = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="qc_results")
    version = relationship("PatientVersion", back_populates="qc_results")


class ClinicalInterpretation(Base):
    __tablename__ = "clinical_interpretations"

    id           = Column(Integer, primary_key=True, index=True)
    patient_id   = Column(String(64), ForeignKey("patients.patient_id"), nullable=False)
    version_id   = Column(Integer, ForeignKey("patient_versions.id"), nullable=True, index=True)
    text         = Column(Text, nullable=False)
    summary      = Column(Text, nullable=True)
    generated_at = Column(DateTime, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="clinical_interpretations")
    version = relationship("PatientVersion", back_populates="interpretations")
