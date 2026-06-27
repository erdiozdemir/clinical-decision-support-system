"""
Enhanced Feature Engineering — Steps 4 & 7.

Step 4: Mutation Engineering
  - Tumor Mutation Burden (TMB)
  - Driver mutation count

Step 7: Build Enriched Feature Matrix
  X = [expression_genes, mutation_genes, TMB, driver_count,
        pathway_scores x8, risk_score]
"""
import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.feature_selection import VarianceThreshold


# ─── Driver gene definitions ──────────────────────────────────────────────────

DRIVER_GENES_MUT = [
    "TP53_mut", "EGFR_mut", "KRAS_mut", "BRAF_mut", "PIK3CA_mut",
    "PTEN_del", "RB1_del", "CDKN2A_del", "HER2_amp", "MYC_amp",
]


# ─── Step 4: Mutation Engineering ────────────────────────────────────────────

def compute_tmb(mut_df: pd.DataFrame) -> pd.Series:
    """
    Tumor Mutation Burden — total number of mutations per patient.
    TMB = sum of all binary mutation flags per row.
    """
    return mut_df.sum(axis=1).rename("TMB")


def compute_driver_count(mut_df: pd.DataFrame) -> pd.Series:
    """
    Count only clinically significant driver gene mutations per patient.
    Only counts columns that exist in the DataFrame.
    """
    available_drivers = [g for g in DRIVER_GENES_MUT if g in mut_df.columns]
    return mut_df[available_drivers].sum(axis=1).rename("driver_count")


# ─── Step 7: Enriched Feature Matrix ─────────────────────────────────────────

def build_enriched_feature_matrix(
    expr_df: pd.DataFrame,
    mut_df: pd.DataFrame,
    pathway_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    labels: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build the complete enriched feature matrix for model training / inference.

    X = [
        expression genes (normalized),
        mutation genes (binary),
        TMB (scalar),
        driver_count (scalar),
        pathway scores x8 (MAPK, PI3K, CELL_CYCLE, P53, HER2, WNT, VEGF, ALK),
        risk_score (0-100),
    ]

    Args:
        expr_df:    Normalized expression DataFrame
        mut_df:     Cleaned mutation DataFrame
        pathway_df: Pathway scores DataFrame (from pathway_scoring)
        risk_df:    Risk scores DataFrame (from risk_scoring)
        labels:     Optional labels DataFrame with 'response' column
    Returns:
        Combined feature DataFrame (optionally with 'response' column)
    """
    # Mutation-derived features
    tmb          = compute_tmb(mut_df)
    driver_count = compute_driver_count(mut_df)

    # Find common patients across all DataFrames
    common_idx = expr_df.index
    for df in [mut_df, pathway_df, risk_df]:
        common_idx = common_idx.intersection(df.index)

    # Align all to common index
    expr_aligned    = expr_df.loc[common_idx]
    mut_aligned     = mut_df.loc[common_idx]
    tmb_aligned     = tmb.loc[common_idx]
    driver_aligned  = driver_count.loc[common_idx]
    pathway_aligned = pathway_df.loc[common_idx]
    risk_aligned    = risk_df.loc[common_idx, ["risk_score"]]

    # Concatenate all features
    combined = pd.concat([
        expr_aligned,
        mut_aligned,
        tmb_aligned,
        driver_aligned,
        pathway_aligned,
        risk_aligned,
    ], axis=1)

    # Attach labels if provided
    if labels is not None and "response" in labels.columns:
        label_aligned = labels.loc[common_idx, "response"]
        combined["response"] = label_aligned

    return combined


# ─── Legacy functions (kept for backward compatibility) ───────────────────────

def merge_data(expr: pd.DataFrame, mut: pd.DataFrame) -> pd.DataFrame:
    """Inner join expression + mutation on patient_id index."""
    return expr.join(mut, how="inner", lsuffix="_expr", rsuffix="_mut")


def create_labels(merged: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Attach response label to merged feature matrix."""
    return merged.join(labels[["response"]], how="inner")


def select_top_features(
    df: pd.DataFrame,
    n: int = 30,
    target_col: str = "response",
) -> pd.DataFrame:
    """Select top N features by variance (excluding target column)."""
    X = df.drop(columns=[target_col], errors="ignore")
    variances = X.var().sort_values(ascending=False)
    top_cols = variances.head(n).index.tolist()
    result = df[top_cols].copy()
    if target_col in df.columns:
        result[target_col] = df[target_col]
    return result


def remove_low_variance(
    df: pd.DataFrame,
    threshold: float = 0.01,
    target_col: str = "response",
) -> pd.DataFrame:
    """Remove near-zero-variance features."""
    X = df.drop(columns=[target_col], errors="ignore")
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    keep_cols = X.columns[selector.get_support()].tolist()
    result = df[keep_cols].copy()
    if target_col in df.columns:
        result[target_col] = df[target_col]
    return result


def build_feature_matrix(
    expr: pd.DataFrame,
    mut: pd.DataFrame,
    labels: pd.DataFrame,
    top_n: int = 30,
) -> pd.DataFrame:
    """Legacy: simple merge + label + top feature selection."""
    merged = merge_data(expr, mut)
    df = create_labels(merged, labels)
    df = select_top_features(df, n=top_n)
    return df
