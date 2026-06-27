"""
SHAP explainability — TreeExplainer for XGBoost with plot generation.
"""
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path


def explain(model, X: pd.DataFrame) -> shap.Explanation:
    """Compute SHAP values using TreeExplainer.

    Args:
        model: Trained XGBClassifier.
        X: Feature matrix (no target column).
    Returns:
        SHAP Explanation object.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    return shap_values


def plot_summary(
    shap_values,
    X: pd.DataFrame,
    output_path: str | Path = "data/processed/shap_summary.png",
    max_display: int = 15,
) -> str:
    """Generate and save SHAP summary beeswarm plot."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_waterfall(
    shap_values,
    idx: int = 0,
    output_path: str | Path = "data/processed/shap_waterfall.png",
) -> str:
    """Generate and save SHAP waterfall plot for a single patient."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_bar(
    shap_values,
    output_path: str | Path = "data/processed/shap_bar.png",
    max_display: int = 15,
) -> str:
    """Generate and save mean absolute SHAP bar chart."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values, plot_type="bar", max_display=max_display, show=False
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(output_path)


def get_top_features(shap_values, feature_names: list, n: int = 10) -> list[dict]:
    """Return top N features by mean absolute SHAP value."""
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    idx_sorted = np.argsort(mean_abs)[::-1][:n]
    return [
        {
            "feature": feature_names[i],
            "importance": float(mean_abs[i]),
        }
        for i in idx_sorted
    ]


def get_patient_shap_features(
    shap_values,
    feature_names: list,
    patient_idx: int = 0,
    n: int = 10,
) -> list[dict]:
    """Return signed per-patient SHAP contributions for explainability UI."""
    vals = shap_values.values[patient_idx]
    idx_sorted = np.argsort(np.abs(vals))[::-1][:n]
    return [
        {
            "feature": feature_names[i],
            "importance": float(abs(vals[i])),
            "shap_value": float(vals[i]),
            "direction": "up" if vals[i] >= 0 else "down",
        }
        for i in idx_sorted
    ]
