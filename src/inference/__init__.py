"""Online inference pipeline — runs all 13 steps for a single patient."""

from .runner import run_patient_pipeline

__all__ = ["run_patient_pipeline"]
