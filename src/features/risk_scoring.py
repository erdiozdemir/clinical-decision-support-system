"""
Molecular Risk Scoring — Step 6 of the precision oncology pipeline.

Computes a composite 0-100 molecular risk score from:
  - Tumor Mutation Burden (TMB)
  - Pathway activity scores (MAPK, PI3K)
  - Key oncogene expression (MYC)
  - Driver mutation count

Risk levels:
  LOW    → 0–33
  MEDIUM → 34–66
  HIGH   → 67–100
"""
import numpy as np
import pandas as pd
from typing import Tuple


# ─── Risk Weights (clinically motivated) ─────────────────────────────────────

RISK_WEIGHTS = {
    "tmb":          0.30,   # Tumor Mutation Burden — genomic instability
    "mapk":         0.25,   # MAPK pathway activation — proliferation
    "pi3k":         0.20,   # PI3K pathway — survival/apoptosis resistance
    "myc_expr":     0.15,   # MYC oncogene expression — proliferation
    "driver_count": 0.10,   # Driver mutation burden
}

# Normalization reference ranges (from TCGA literature / synthetic calibration)
TMB_MAX        = 20.0   # mutations — above this is hypermutated
PATHWAY_MAX    = 5.0    # max expected pathway score after z-norm
MYC_MAX        = 5.0    # max expected MYC z-score
DRIVER_MAX     = 7.0    # max driver genes mutated


def _clamp_normalize(value: float, max_val: float) -> float:
    """Normalize value to [0, 1] range, clamped."""
    return float(np.clip(value / max_val, 0.0, 1.0))


def compute_risk_score(
    tmb: float,
    mapk_score: float,
    pi3k_score: float,
    myc_expr: float,
    driver_count: float,
) -> float:
    """
    Compute molecular risk score (0–100).

    Args:
        tmb:          Tumor Mutation Burden (total mutations per patient)
        mapk_score:   MAPK pathway activity score
        pi3k_score:   PI3K pathway activity score
        myc_expr:     MYC gene expression (normalized)
        driver_count: Number of driver gene mutations
    Returns:
        Float risk score in [0, 100]
    """
    # Normalize each component to [0,1]
    n_tmb    = _clamp_normalize(tmb, TMB_MAX)
    n_mapk   = _clamp_normalize(abs(mapk_score), PATHWAY_MAX)
    n_pi3k   = _clamp_normalize(abs(pi3k_score), PATHWAY_MAX)
    n_myc    = _clamp_normalize(abs(myc_expr), MYC_MAX)
    n_driver = _clamp_normalize(driver_count, DRIVER_MAX)

    raw = (
        RISK_WEIGHTS["tmb"]          * n_tmb    +
        RISK_WEIGHTS["mapk"]         * n_mapk   +
        RISK_WEIGHTS["pi3k"]         * n_pi3k   +
        RISK_WEIGHTS["myc_expr"]     * n_myc    +
        RISK_WEIGHTS["driver_count"] * n_driver
    )
    return round(raw * 100, 2)


def classify_risk(score: float) -> str:
    """Classify risk score into LOW / MEDIUM / HIGH."""
    if score >= 67:
        return "HIGH"
    elif score >= 34:
        return "MEDIUM"
    return "LOW"


def compute_risk_score_from_row(
    row: pd.Series,
    pathway_scores: dict,
) -> Tuple[float, str]:
    """
    Compute risk score directly from a feature row + pathway scores dict.
    Handles missing features gracefully.
    """
    tmb          = float(row.get("TMB", 0))
    driver_count = float(row.get("driver_count", 0))
    mapk_score   = float(pathway_scores.get("MAPK_score", 0))
    pi3k_score   = float(pathway_scores.get("PI3K_score", 0))
    myc_expr     = float(row.get("MYC", 0))

    score = compute_risk_score(tmb, mapk_score, pi3k_score, myc_expr, driver_count)
    level = classify_risk(score)
    return score, level


def compute_all_risk_scores(
    df: pd.DataFrame,
    pathway_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute risk scores for all patients.

    Args:
        df:          Feature DataFrame with TMB, driver_count, MYC columns
        pathway_df:  Pathway scores DataFrame (from pathway_scoring.score_all_pathways)
    Returns:
        DataFrame with 'risk_score' and 'risk_level' columns
    """
    results = []
    for patient_id in df.index:
        row = df.loc[patient_id]
        p_scores = pathway_df.loc[patient_id].to_dict() if patient_id in pathway_df.index else {}
        score, level = compute_risk_score_from_row(row, p_scores)
        results.append({
            "patient_id": patient_id,
            "risk_score": score,
            "risk_level": level,
        })
    return pd.DataFrame(results).set_index("patient_id")
