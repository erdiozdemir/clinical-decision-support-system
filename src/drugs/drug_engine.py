"""
Drug Matching Engine — Step 10 of the precision oncology pipeline.

Rule-based MVP implementation.
Future upgrade path: GDSC / CTRPv2 / DepMap databases.

Evidence levels:
  A = FDA approved / multiple RCTs
  B = Clinical trials / strong preclinical
  C = Preclinical / emerging evidence
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pandas as pd


# ─── Drug Recommendation dataclass ───────────────────────────────────────────

@dataclass
class DrugRecommendation:
    drug_name: str
    target: str
    evidence_level: str          # A | B | C
    mechanism: str
    biomarker: str               # The feature that triggered this recommendation
    biomarker_value: float = 0.0

    def to_dict(self) -> dict:
        return {
            "drug_name": self.drug_name,
            "target": self.target,
            "evidence_level": self.evidence_level,
            "mechanism": self.mechanism,
            "biomarker": self.biomarker,
            "biomarker_value": round(self.biomarker_value, 4),
        }


# ─── Drug Rule Database ───────────────────────────────────────────────────────
# Format: (drug_name, target, evidence_level, mechanism)

DRUG_RULES: Dict[str, List[tuple]] = {
    # EGFR — high expression or mutation
    "EGFR_high": [
        ("Erlotinib",    "EGFR",     "A", "EGFR TKI — reversible inhibitor"),
        ("Gefitinib",    "EGFR",     "A", "EGFR TKI — first generation"),
        ("Osimertinib",  "EGFR",     "A", "EGFR TKI — third gen, CNS penetrant"),
    ],
    "EGFR_mut": [
        ("Erlotinib",    "EGFR",     "A", "EGFR TKI — approved for EGFR-mut NSCLC"),
        ("Afatinib",     "EGFR/HER2","A", "Pan-HER TKI"),
    ],

    # BRAF mutation
    "BRAF_mut": [
        ("Vemurafenib",  "BRAF V600E","A", "BRAF V600E inhibitor"),
        ("Dabrafenib",   "BRAF",      "A", "BRAF inhibitor"),
        ("Trametinib",   "MEK",       "A", "MEK inhibitor — combine with BRAF inhibitor"),
    ],

    # KRAS mutation
    "KRAS_mut": [
        ("Sotorasib",    "KRAS G12C", "A", "KRAS G12C covalent inhibitor"),
        ("Adagrasib",    "KRAS G12C", "A", "KRAS G12C inhibitor — CNS active"),
    ],

    # PIK3CA mutation
    "PIK3CA_mut": [
        ("Alpelisib",    "PI3K-alpha","A", "PI3K-alpha inhibitor"),
        ("Idelalisib",   "PI3K-delta","A", "PI3K-delta inhibitor"),
        ("Everolimus",   "mTOR",      "B", "mTOR inhibitor — downstream PI3K"),
    ],

    # HER2 amplification
    "HER2_amp": [
        ("Trastuzumab",  "HER2",     "A", "Anti-HER2 monoclonal antibody"),
        ("Pertuzumab",   "HER2",     "A", "HER2 dimerization inhibitor"),
        ("Lapatinib",    "HER2/EGFR","A", "Dual HER2/EGFR TKI"),
    ],
    "HER2_high": [
        ("Trastuzumab deruxtecan","HER2","A", "HER2-directed ADC"),
    ],

    # TP53 mutation
    "TP53_mut": [
        ("APR-246 (Eprenetapopt)","p53","B", "p53 reactivator / mutant p53 rescue"),
        ("Pembrolizumab", "PD-1",   "B", "Immune checkpoint — TP53-mut tumors often immunogenic"),
    ],

    # PTEN deletion
    "PTEN_del": [
        ("Temsirolimus", "mTOR",    "A", "mTOR inhibitor — PTEN-null sensitization"),
        ("Everolimus",   "mTOR",    "A", "mTOR inhibitor"),
        ("Alpelisib",    "PI3K",    "B", "PI3K inhibitor — PTEN-null context"),
    ],

    # MYC amplification / high expression
    "MYC_high": [
        ("BET-bromodomain inhibitors","BRD4/MYC","C",
         "Experimental: suppress MYC transcription"),
        ("Aurora B inhibitors",       "AURKB",   "C",
         "MYC-driven proliferation dependency"),
    ],

    # RB1 deletion / Cell Cycle dysregulation
    "RB1_del": [
        ("Palbociclib",  "CDK4/6",  "A", "CDK4/6 inhibitor — cell cycle arrest"),
        ("Ribociclib",   "CDK4/6",  "A", "CDK4/6 inhibitor"),
        ("Abemaciclib",  "CDK4/6",  "A", "CDK4/6 inhibitor — also CNS active"),
    ],

    # High MAPK pathway activity
    "MAPK_high": [
        ("Binimetinib",  "MEK",     "A", "MEK inhibitor — MAPK pathway"),
        ("Cobimetinib",  "MEK",     "A", "MEK inhibitor"),
    ],

    # High risk score
    "HIGH_RISK": [
        ("Pembrolizumab","PD-1",    "A", "Immune checkpoint — high TMB/MSI tumors"),
        ("Atezolizumab", "PD-L1",   "A", "PD-L1 immune checkpoint"),
    ],
}

# Thresholds (on normalized expression values)
EXPRESSION_HIGH_THRESHOLD = 0.5
EXPRESSION_LOW_THRESHOLD  = -0.5


# ─── Matching Logic ───────────────────────────────────────────────────────────

def match_drugs(
    expr_row: pd.Series,
    mut_row: pd.Series,
    pathway_scores: Dict[str, float],
    risk_score: float = 0,
    risk_level: str = "LOW",
) -> List[DrugRecommendation]:
    """
    Match drug recommendations based on genomic profile.

    Args:
        expr_row:       Normalized expression Series for one patient
        mut_row:        Binary mutation Series for one patient
        pathway_scores: Dict {pathway_name: score}
        risk_score:     Molecular risk score (0-100)
        risk_level:     "LOW" | "MEDIUM" | "HIGH"
    Returns:
        List of DrugRecommendation objects, deduplicated
    """
    recommendations = []
    seen_drugs = set()

    def add_drugs(rule_key: str, biomarker: str, biomarker_val: float):
        for drug_name, target, evidence, mechanism in DRUG_RULES.get(rule_key, []):
            if drug_name not in seen_drugs:
                seen_drugs.add(drug_name)
                recommendations.append(DrugRecommendation(
                    drug_name=drug_name,
                    target=target,
                    evidence_level=evidence,
                    mechanism=mechanism,
                    biomarker=biomarker,
                    biomarker_value=biomarker_val,
                ))

    # ── Expression-based rules
    for gene in ["EGFR", "HER2", "MYC"]:
        if gene in expr_row.index:
            val = float(expr_row[gene])
            if val > EXPRESSION_HIGH_THRESHOLD:
                add_drugs(f"{gene}_high", gene, val)

    # ── Mutation-based rules
    mutation_map = {
        "EGFR_mut":    "EGFR_mut",
        "BRAF_mut":    "BRAF_mut",
        "KRAS_mut":    "KRAS_mut",
        "PIK3CA_mut":  "PIK3CA_mut",
        "HER2_amp":    "HER2_amp",
        "TP53_mut":    "TP53_mut",
        "PTEN_del":    "PTEN_del",
        "RB1_del":     "RB1_del",
    }
    for mut_col, rule_key in mutation_map.items():
        if mut_col in mut_row.index and int(mut_row[mut_col]) == 1:
            add_drugs(rule_key, mut_col, 1.0)

    # ── Pathway-based rules
    mapk = pathway_scores.get("MAPK_score", 0)
    if mapk > 1.5:
        add_drugs("MAPK_high", "MAPK_score", mapk)

    # ── Risk-based rules
    if risk_level == "HIGH":
        add_drugs("HIGH_RISK", "risk_score", risk_score)

    # Sort by evidence level (A > B > C)
    level_order = {"A": 0, "B": 1, "C": 2}
    recommendations.sort(key=lambda r: level_order.get(r.evidence_level, 3))

    return recommendations[:10]  # Return top 10


def format_drug_summary(recommendations: List[DrugRecommendation]) -> str:
    """Human-readable drug summary for reports."""
    if not recommendations:
        return "No specific targeted therapy identified based on current genomic profile."
    lines = []
    for r in recommendations:
        lines.append(
            f"• {r.drug_name} [{r.evidence_level}] — targets {r.target} "
            f"({r.mechanism})"
        )
    return "\n".join(lines)
