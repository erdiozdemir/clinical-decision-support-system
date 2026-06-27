"""
Preprocessing module — Step 2 (QC) + Step 3 (Normalization).
Upgraded with: log1p transform, StandardScaler, z-score/IQR outlier detection,
SimpleImputer, and structured QC reporting.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


# ─── QC Report ────────────────────────────────────────────────────────────────

@dataclass
class QCReport:
    qc_passed: bool
    n_patients: int
    n_genes: int
    outlier_genes: List[str] = field(default_factory=list)
    outlier_patients: List[str] = field(default_factory=list)
    imputed_cells: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "qc_passed": self.qc_passed,
            "n_patients": self.n_patients,
            "n_genes": self.n_genes,
            "outlier_genes": self.outlier_genes,
            "outlier_patients": self.outlier_patients,
            "imputed_cells": self.imputed_cells,
            "warnings": self.warnings,
        }


# ─── Step 2: Quality Control ──────────────────────────────────────────────────

def detect_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0) -> dict:
    """
    Detect outlier genes (columns) using z-score.
    Returns dict: {gene: n_outlier_patients}
    """
    if len(df) < 2:
        return {}  # z-score requires a cohort; skip for single-patient inference

    filled = df.fillna(df.mean())
    z = np.abs(stats.zscore(filled.values, axis=0, nan_policy="omit"))
    if z.ndim == 1:
        z = z.reshape(1, -1)

    outlier_genes = {}
    for i, col in enumerate(df.columns):
        col_outliers = z[:, i] > threshold
        if np.any(col_outliers):
            outlier_genes[col] = int(col_outliers.sum())
    return outlier_genes


def detect_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> dict:
    """
    Detect outlier genes using IQR method.
    Returns dict: {gene: n_outlier_patients}
    """
    q1 = df.quantile(0.25)
    q3 = df.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    outliers = {}
    for col in df.columns:
        n = ((df[col] < lower[col]) | (df[col] > upper[col])).sum()
        if n > 0:
            outliers[col] = int(n)
    return outliers


def impute_missing(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """
    Impute missing values using sklearn SimpleImputer.
    Returns imputed DataFrame (preserves index and columns).
    """
    imputer = SimpleImputer(strategy=strategy)
    arr = imputer.fit_transform(df)
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


def run_qc(
    df: pd.DataFrame,
    zscore_threshold: float = 3.0,
    iqr_factor: float = 1.5,
) -> tuple[pd.DataFrame, QCReport]:
    """
    Full QC pipeline:
    1. Count and impute missing values
    2. Detect outliers (z-score + IQR)
    3. Return cleaned DataFrame + QCReport

    Outliers are NOT removed — they are flagged in the report.
    """
    warnings = []
    imputed_cells = int(df.isnull().sum().sum())

    # Impute
    df_clean = impute_missing(df)

    # Outlier detection
    z_outliers  = detect_outliers_zscore(df_clean, zscore_threshold)
    iqr_outliers = detect_outliers_iqr(df_clean, iqr_factor)

    # Union of outlier genes
    all_outlier_genes = list(set(z_outliers.keys()) | set(iqr_outliers.keys()))

    if all_outlier_genes:
        warnings.append(
            f"Outlier expression detected in {len(all_outlier_genes)} genes "
            f"(z>{zscore_threshold} or IQR): {all_outlier_genes[:5]}..."
        )

    if imputed_cells > 0:
        warnings.append(f"Imputed {imputed_cells} missing values using mean strategy")

    report = QCReport(
        qc_passed=True,  # We flag but don't block on outliers
        n_patients=len(df_clean),
        n_genes=len(df_clean.columns),
        outlier_genes=all_outlier_genes,
        imputed_cells=imputed_cells,
        warnings=warnings,
    )
    return df_clean, report


# ─── Step 3: Normalization ─────────────────────────────────────────────────────

def log1p_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply np.log1p to all expression values.
    Handles negative values by shifting to ensure non-negative input.
    """
    # Shift if any negative values (shouldn't happen for raw counts, but be safe)
    min_val = df.min().min()
    if min_val < 0:
        df = df - min_val
    return np.log1p(df)


def standard_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Apply sklearn StandardScaler (z-score normalization).
    Returns scaled DataFrame and fitted scaler (for inference time use).
    """
    scaler = StandardScaler()
    arr = scaler.fit_transform(df)
    return pd.DataFrame(arr, index=df.index, columns=df.columns), scaler


def normalize_expression_full(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Full normalization pipeline: log1p → StandardScaler.
    Returns (normalized_df, fitted_scaler).
    """
    df_log = log1p_transform(df)
    df_scaled, scaler = standard_scale(df_log)
    return df_scaled, scaler


def normalize_expression_inference(
    df: pd.DataFrame,
    scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Apply training-time normalization at inference: log1p → fitted StandardScaler.transform().
    """
    df_log = log1p_transform(df)
    arr = scaler.transform(df_log)
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ─── Legacy functions (kept for compatibility) ────────────────────────────────

def normalize_expression(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy: simple z-score. Use normalize_expression_full() for production."""
    return (df - df.mean()) / (df.std() + 1e-8)


def filter_low_expression(df: pd.DataFrame, threshold: float = 1.0) -> pd.DataFrame:
    """Remove genes with mean expression below threshold."""
    return df.loc[:, df.mean(axis=0) > threshold]


def filter_low_variance(df: pd.DataFrame, percentile: float = 10.0) -> pd.DataFrame:
    """Remove genes in the bottom percentile of variance."""
    variances = df.var(axis=0)
    cutoff = np.percentile(variances, percentile)
    return df.loc[:, variances > cutoff]


def handle_missing(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """Legacy missing handler. Use impute_missing() for production."""
    if strategy == "drop":
        return df.dropna()
    elif strategy == "median":
        return df.fillna(df.median())
    return df.fillna(df.mean())


def preprocess_expression(
    df: pd.DataFrame,
    expr_threshold: float = 0.5,
    normalize: bool = True,
) -> pd.DataFrame:
    """Legacy preprocessor. Use run_qc() + normalize_expression_full() for production."""
    df = handle_missing(df)
    df = filter_low_expression(df, threshold=expr_threshold)
    if normalize:
        df = normalize_expression(df)
    return df


def preprocess_mutation(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure mutation data is binary and clean."""
    df = handle_missing(df, strategy="median")
    return df.astype(int)
