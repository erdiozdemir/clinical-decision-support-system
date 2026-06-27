"""
Pathway Activity Scoring — Step 5 of the precision oncology pipeline.

Computes pathway activity scores from gene expression values.
Each pathway score = mean expression of its member genes (that are present in data).

Supported pathways (expandable):
  MAPK       → KRAS, BRAF, EGFR, MET
  PI3K       → PIK3CA, PTEN, AKT1
  CELL_CYCLE → RB1, CDKN2A, MYC
  P53        → TP53, MDM2
  HER2       → HER2, EGFR
  WNT        → MYC, RB1
  VEGF       → VEGFR, MET, FGFR1
  ALK        → ALK, RET, MET
"""
from typing import Dict, List, Optional
import pandas as pd
import numpy as np


# ─── Pathway Gene Sets ────────────────────────────────────────────────────────

PATHWAY_GENE_SETS: Dict[str, List[str]] = {
    "MAPK":       ["KRAS", "BRAF", "EGFR", "MET"],
    "PI3K":       ["PIK3CA", "PTEN", "AKT1"],
    "CELL_CYCLE": ["RB1", "CDKN2A", "MYC"],
    "P53":        ["TP53", "MDM2"],
    "HER2":       ["HER2", "EGFR"],
    "WNT":        ["MYC", "RB1"],
    "VEGF":       ["VEGFR", "MET", "FGFR1"],
    "ALK":        ["ALK", "RET", "MET"],
}

PATHWAY_DESCRIPTIONS: Dict[str, str] = {
    "MAPK":       "RAS/MAPK proliferation signaling",
    "PI3K":       "PI3K/AKT/mTOR survival pathway",
    "CELL_CYCLE": "Cell cycle regulation (RB/CDK)",
    "P53":        "p53 tumor suppressor pathway",
    "HER2":       "HER2/EGFR receptor tyrosine kinase",
    "WNT":        "WNT/MYC proliferation",
    "VEGF":       "VEGF angiogenesis pathway",
    "ALK":        "ALK/RET/MET kinase signaling",
}


# ─── Scoring Functions ────────────────────────────────────────────────────────

def score_pathway(
    expr_row: pd.Series,
    gene_set: List[str],
) -> float:
    """
    Compute pathway activity score for a single patient.
    Score = mean expression of available pathway genes.
    Genes missing from the expression data are ignored.
    """
    available = [g for g in gene_set if g in expr_row.index]
    if not available:
        return 0.0
    return float(expr_row[available].mean())


def score_all_pathways(expr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all pathway scores for all patients.

    Args:
        expr_df: Normalized expression DataFrame (patients × genes).
    Returns:
        DataFrame (patients × pathways) with pathway activity scores.
    """
    scores = {}
    for pathway, genes in PATHWAY_GENE_SETS.items():
        scores[f"{pathway}_score"] = expr_df.apply(
            lambda row: score_pathway(row, genes), axis=1
        )
    return pd.DataFrame(scores, index=expr_df.index)


def score_pathways_single(expr_row: pd.Series) -> Dict[str, float]:
    """
    Compute all pathway scores for a single patient row.
    Returns: {"MAPK_score": 3.8, "PI3K_score": 2.4, ...}
    """
    return {
        f"{pathway}_score": score_pathway(expr_row, genes)
        for pathway, genes in PATHWAY_GENE_SETS.items()
    }


def get_activated_pathways(
    pathway_scores: Dict[str, float],
    threshold: float = 1.0,
) -> List[str]:
    """
    Return pathways with score above threshold (activated).
    """
    return [
        name.replace("_score", "")
        for name, score in pathway_scores.items()
        if score > threshold
    ]


def summarize_pathways(pathway_scores: Dict[str, float]) -> dict:
    """Return rich summary with scores, descriptions, and activation status."""
    return {
        name.replace("_score", ""): {
            "score": round(score, 4),
            "description": PATHWAY_DESCRIPTIONS.get(name.replace("_score", ""), ""),
            "activated": score > 1.0,
        }
        for name, score in pathway_scores.items()
    }
