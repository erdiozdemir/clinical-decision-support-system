"""
Data loading module — Phase 1 uses synthetic CSV data.
Interface is stable: swap data source (TCGA, etc.) without changing the pipeline.
"""
from io import StringIO
import pandas as pd
from pathlib import Path


def load_expression(path: str | Path) -> pd.DataFrame:
    """Load gene expression CSV. Index is patient_id."""
    df = pd.read_csv(path)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    return df


def load_mutation(path: str | Path) -> pd.DataFrame:
    """Load mutation profile CSV. Index is patient_id."""
    df = pd.read_csv(path)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    return df


def load_labels(path: str | Path) -> pd.DataFrame:
    """Load labels CSV. Returns Series with patient_id index."""
    df = pd.read_csv(path)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    return df


def load_all(
    expr_path: str | Path,
    mut_path: str | Path,
    labels_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper — returns (expression, mutation, labels)."""
    expr = load_expression(expr_path)
    mut = load_mutation(mut_path)
    labels = load_labels(labels_path)
    return expr, mut, labels


def load_expression_from_upload(content: bytes | str) -> pd.DataFrame:
    """Load expression CSV from uploaded file content."""
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")
    df = pd.read_csv(StringIO(content))
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    return df


def load_mutation_from_upload(content: bytes | str) -> pd.DataFrame:
    """Load mutation CSV from uploaded file content."""
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")
    df = pd.read_csv(StringIO(content))
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    return df


def extract_patient_row(
    df: pd.DataFrame,
    patient_id: str,
) -> pd.DataFrame:
    """Return a single-patient DataFrame slice, matching patient_id or first row."""
    if patient_id in df.index:
        return df.loc[[patient_id]]
    if len(df) == 1:
        return df.iloc[[0]]
    raise ValueError(
        f"Patient '{patient_id}' not found in data. "
        f"Available: {list(df.index[:5])}{'...' if len(df) > 5 else ''}"
    )


if __name__ == "__main__":
    import os
    base = Path(__file__).resolve().parents[2] / "data" / "raw"
    expr, mut, labels = load_all(
        base / "expression_sample.csv",
        base / "mutation_sample.csv",
        base / "labels_sample.csv",
    )
    print(f"Expression shape: {expr.shape}")
    print(f"Mutation shape:   {mut.shape}")
    print(f"Labels shape:     {labels.shape}")
    print(expr.head(3))
