"""
Clinical Interpretation Generator — Step 11.

LLM-free, template-based clinical text generation.
Produces a structured clinical paragraph from genomic analysis results.
"""
from typing import List, Dict, Optional
import pandas as pd


# ─── Interpretation templates ─────────────────────────────────────────────────

EXPRESSION_DESCRIPTORS = {
    "high":   ["elevated", "overexpressed", "markedly elevated", "significantly upregulated"],
    "normal": ["within normal range", "normally expressed", "at baseline levels"],
    "low":    ["suppressed", "downregulated", "reduced expression"],
}

PATHWAY_DESCRIPTORS = {
    "MAPK":       "RAS/MAPK proliferation signaling",
    "PI3K":       "PI3K/AKT survival pathway",
    "CELL_CYCLE": "cell cycle dysregulation",
    "P53":        "p53 tumor suppressor pathway",
    "HER2":       "HER2/EGFR receptor signaling",
    "WNT":        "WNT/MYC oncogenic signaling",
    "VEGF":       "VEGF-driven angiogenesis",
    "ALK":        "ALK/RET kinase signaling",
}

RISK_SENTENCES = {
    "HIGH":   "Molecular risk stratification indicates a HIGH-RISK genomic profile, suggesting aggressive tumor biology.",
    "MEDIUM": "Molecular risk stratification indicates an INTERMEDIATE-RISK genomic profile.",
    "LOW":    "Molecular risk stratification indicates a LOW-RISK genomic profile.",
}

PREDICTION_SENTENCES = {
    1: "AI model predicts DRUG RESPONSE (Responder) with {confidence}% confidence.",
    0: "AI model predicts NO DRUG RESPONSE (Non-Responder) with {confidence}% confidence.",
}


def _describe_expression(value: float, threshold: float = 0.5) -> str:
    """Return expression descriptor based on normalized value."""
    import random
    random.seed(42)
    if value > threshold:
        descs = EXPRESSION_DESCRIPTORS["high"]
    elif value < -threshold:
        descs = EXPRESSION_DESCRIPTORS["low"]
    else:
        descs = EXPRESSION_DESCRIPTORS["normal"]
    return descs[0]  # Deterministic — always first


def generate_interpretation(
    patient_id: str,
    prediction: dict,
    pathway_scores: Dict[str, float],
    drug_recommendations: list,
    risk_score: float,
    risk_level: str,
    shap_top_features: List[Dict],
    expr_row: Optional[pd.Series] = None,
    mut_row: Optional[pd.Series] = None,
    cancer_type: str = "",
    stage: str = "",
) -> str:
    """
    Generate a structured clinical interpretation paragraph.

    Args:
        patient_id:           Patient identifier
        prediction:           dict from predict() with label, confidence, probabilities
        pathway_scores:       {pathway_name: score} dict
        drug_recommendations: List of DrugRecommendation objects
        risk_score:           Molecular risk score (0-100)
        risk_level:           "LOW" | "MEDIUM" | "HIGH"
        shap_top_features:    [{"feature": str, "importance": float}, ...]
        expr_row:             Optional normalized expression Series
        mut_row:              Optional mutation binary Series
        cancer_type:          e.g. "LUAD"
        stage:                e.g. "III"
    Returns:
        Multi-line clinical interpretation string
    """
    lines = []

    # ── Section 1: Patient Header
    cancer_str = f" ({cancer_type}, Stage {stage})" if cancer_type else ""
    lines.append(f"CLINICAL INTERPRETATION — Patient {patient_id}{cancer_str}")
    lines.append("=" * 70)
    lines.append("")

    # ── Section 2: Key genomic alterations
    alterations = []
    if mut_row is not None:
        for gene_mut in ["TP53_mut", "EGFR_mut", "KRAS_mut", "BRAF_mut", "PIK3CA_mut",
                          "HER2_amp", "PTEN_del", "RB1_del", "MYC_amp"]:
            gene_name = gene_mut.replace("_mut", "").replace("_amp", " amplification").replace("_del", " deletion")
            if gene_mut in mut_row.index and int(mut_row[gene_mut]) == 1:
                alterations.append(gene_name)

    if expr_row is not None:
        for gene in ["EGFR", "HER2", "MYC", "KRAS", "BRAF"]:
            if gene in expr_row.index:
                val = float(expr_row[gene])
                if abs(val) > 0.5:
                    desc = _describe_expression(val)
                    alterations.append(f"{gene} ({desc}, z={val:.2f})")

    if alterations:
        lines.append("GENOMIC PROFILE:")
        lines.append(f"  Patient demonstrates {', '.join(alterations[:5])}.")
    else:
        lines.append("GENOMIC PROFILE:")
        lines.append("  No major driver alterations detected in profiled genes.")
    lines.append("")

    # ── Section 3: Activated pathways
    activated = [
        PATHWAY_DESCRIPTORS.get(k.replace("_score", ""), k.replace("_score", ""))
        for k, v in pathway_scores.items()
        if v > 1.0
    ]
    if activated:
        lines.append("PATHWAY ACTIVITY:")
        lines.append(f"  Activated: {', '.join(activated[:4])}.")
        top_pathway = max(pathway_scores, key=pathway_scores.get)
        top_name = top_pathway.replace("_score", "")
        lines.append(
            f"  Highest activity: {PATHWAY_DESCRIPTORS.get(top_name, top_name)} "
            f"(score: {pathway_scores[top_pathway]:.2f})."
        )
    else:
        lines.append("PATHWAY ACTIVITY:")
        lines.append("  No significantly activated pathways detected.")
    lines.append("")

    # ── Section 4: Risk stratification
    lines.append("MOLECULAR RISK:")
    lines.append(f"  Risk Score: {risk_score:.1f}/100 — {risk_level}")
    lines.append(f"  {RISK_SENTENCES[risk_level]}")
    lines.append("")

    # ── Section 5: AI prediction
    lines.append("AI PREDICTION:")
    confidence = prediction.get("confidence", 0)
    label = prediction.get("label", "Unknown")
    pred_val = prediction.get("prediction", -1)
    sentence = PREDICTION_SENTENCES.get(pred_val, "Prediction unavailable.")
    lines.append(f"  {sentence.format(confidence=confidence)}")
    if shap_top_features:
        top = shap_top_features[0]
        lines.append(
            f"  Primary driver of prediction: {top['feature']} "
            f"(SHAP importance: {top['importance']:.3f})."
        )
    lines.append("")

    # ── Section 6: Drug recommendations
    lines.append("THERAPEUTIC RECOMMENDATIONS:")
    if drug_recommendations:
        # Group by evidence level
        level_a = [d for d in drug_recommendations if d.evidence_level == "A"]
        level_b = [d for d in drug_recommendations if d.evidence_level == "B"]

        if level_a:
            names = [d.drug_name for d in level_a[:3]]
            lines.append(f"  [Evidence A] {', '.join(names)}")

        if level_b:
            names = [d.drug_name for d in level_b[:2]]
            lines.append(f"  [Evidence B] {', '.join(names)}")

        # Highlight top drug
        top_drug = drug_recommendations[0]
        lines.append(
            f"  Primary recommendation: {top_drug.drug_name} — {top_drug.mechanism}."
        )
    else:
        lines.append("  No specific targeted therapy identified. Consider standard of care.")
    lines.append("")

    # ── Section 7: Disclaimer
    lines.append("-" * 70)
    lines.append(
        "DISCLAIMER: This interpretation is generated by an AI model for "
        "decision support purposes only. All clinical decisions must be reviewed "
        "and confirmed by qualified oncologists and healthcare professionals."
    )

    return "\n".join(lines)


def generate_short_summary(
    prediction: dict,
    risk_level: str,
    top_drug: Optional[str],
    top_feature: Optional[str],
) -> str:
    """One-paragraph summary for dashboard display."""
    label      = prediction.get("label", "Unknown")
    confidence = prediction.get("confidence", 0)
    drug_str   = f"Recommended therapy: {top_drug}." if top_drug else ""
    feat_str   = f"Top biomarker: {top_feature}." if top_feature else ""
    return (
        f"Model predicts {label} ({confidence}% confidence). "
        f"Molecular risk: {risk_level}. "
        f"{feat_str} {drug_str}"
    ).strip()
