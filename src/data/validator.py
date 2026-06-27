"""
Validation Engine — Step 1 of the precision oncology pipeline.
Validates expression and mutation CSV files before any processing.
"""
from dataclasses import dataclass, field
from typing import List
import pandas as pd
import numpy as np


# ─── Required gene sets ───────────────────────────────────────────────────────

REQUIRED_EXPRESSION_GENES = [
    "TP53", "EGFR", "KRAS", "PIK3CA", "PTEN", "MYC", "BRAF",
]

REQUIRED_MUTATION_GENES = [
    "TP53_mut", "EGFR_mut", "KRAS_mut", "BRAF_mut", "PIK3CA_mut",
]


# ─── Result dataclasses ───────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    valid: bool
    genes_found: int
    mutations_found: int
    missing_required_genes: List[str] = field(default_factory=list)
    missing_required_mutations: List[str] = field(default_factory=list)
    duplicate_patients: List[str] = field(default_factory=list)
    null_counts: dict = field(default_factory=dict)
    invalid_mutation_genes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "genes_found": self.genes_found,
            "mutations_found": self.mutations_found,
            "missing_required_genes": self.missing_required_genes,
            "missing_required_mutations": self.missing_required_mutations,
            "duplicate_patients": self.duplicate_patients,
            "null_counts": self.null_counts,
            "invalid_mutation_genes": self.invalid_mutation_genes,
            "warnings": self.warnings,
            "errors": self.errors,
        }


# ─── Validation functions ─────────────────────────────────────────────────────

def validate_expression(df: pd.DataFrame) -> ValidationResult:
    """
    Validate gene expression DataFrame.

    Checks:
    - Required genes are present
    - No duplicate patient IDs (index)
    - Null values per gene
    - Numeric values only
    """
    errors = []
    warnings = []

    # Check required genes
    missing = [g for g in REQUIRED_EXPRESSION_GENES if g not in df.columns]
    if missing:
        errors.append(f"Missing required genes: {missing}")

    # Duplicate patients
    dupes = df.index[df.index.duplicated()].tolist()
    if dupes:
        errors.append(f"Duplicate patient IDs: {dupes}")

    # Null values
    null_counts = df.isnull().sum()
    null_dict = {k: int(v) for k, v in null_counts.items() if v > 0}
    if null_dict:
        warnings.append(f"Null values detected in {len(null_dict)} genes — will be imputed")

    # Non-numeric columns
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        errors.append(f"Non-numeric columns: {non_numeric}")

    return ValidationResult(
        valid=len(errors) == 0,
        genes_found=len(df.columns),
        mutations_found=0,
        missing_required_genes=missing,
        duplicate_patients=dupes,
        null_counts=null_dict,
        warnings=warnings,
        errors=errors,
    )


def validate_mutation(df: pd.DataFrame) -> ValidationResult:
    """
    Validate mutation profile DataFrame.

    Checks:
    - Required mutation columns present
    - All values are binary (0 or 1)
    - No duplicate patients
    """
    errors = []
    warnings = []
    invalid_genes = []

    # Required mutations
    missing = [g for g in REQUIRED_MUTATION_GENES if g not in df.columns]
    if missing:
        errors.append(f"Missing required mutation genes: {missing}")

    # Binary check per column
    for col in df.columns:
        unique_vals = set(df[col].dropna().unique())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            invalid_genes.append(col)
            errors.append(f"Column '{col}' contains non-binary values: {unique_vals}")

    # Duplicates
    dupes = df.index[df.index.duplicated()].tolist()
    if dupes:
        errors.append(f"Duplicate patient IDs: {dupes}")

    return ValidationResult(
        valid=len(errors) == 0,
        genes_found=0,
        mutations_found=len(df.columns),
        missing_required_mutations=missing,
        invalid_mutation_genes=invalid_genes,
        duplicate_patients=dupes,
        warnings=warnings,
        errors=errors,
    )


def validate_all(expr_df: pd.DataFrame, mut_df: pd.DataFrame) -> dict:
    """Run validation on both expression and mutation DataFrames."""
    expr_result = validate_expression(expr_df)
    mut_result  = validate_mutation(mut_df)

    combined_valid = expr_result.valid and mut_result.valid
    return {
        "valid": combined_valid,
        "expression": expr_result.to_dict(),
        "mutation": mut_result.to_dict(),
        "summary": {
            "genes_found": expr_result.genes_found,
            "mutations_found": mut_result.mutations_found,
            "total_errors": len(expr_result.errors) + len(mut_result.errors),
            "total_warnings": len(expr_result.warnings) + len(mut_result.warnings),
        },
    }
