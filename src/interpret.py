"""
Feature interpretation for trained classifiers.

Ranks genes/features by:
  - Logistic regression: absolute coefficient magnitude (|coef|)
  - Random forest: impurity-based feature_importances_

Saves CSV tables and bar plots under results/. Interpretation is associative,
not causal — important for educational honesty in a portfolio project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train_models import RANDOM_STATE, train_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

LR_IMPORTANCE_CSV = RESULTS_DIR / "logistic_feature_importance.csv"
RF_IMPORTANCE_CSV = RESULTS_DIR / "random_forest_feature_importance.csv"
LR_IMPORTANCE_PNG = RESULTS_DIR / "logistic_feature_importance.png"
RF_IMPORTANCE_PNG = RESULTS_DIR / "random_forest_feature_importance.png"

PLOT_COLOR_LR = "#D65A8F"
PLOT_COLOR_RF = "#9B7EC8"


def logistic_feature_importance(
    model: Any,
    feature_names: list[str],
    class_labels: list,
) -> pd.DataFrame:
    """
    Rank features by |coefficient| for binary logistic regression.

    Positive coefficient → higher score for the positive class (second sorted label).
    """
    if not hasattr(model, "coef_"):
        raise ValueError("Model has no coef_ attribute (expected LogisticRegression).")

    coefs = np.asarray(model.coef_)
    # Binary: shape (1, n_features); multiclass: use first row as fallback.
    weights = coefs[0] if coefs.ndim == 2 else coefs
    if len(weights) != len(feature_names):
        raise ValueError(
            f"coef length ({len(weights)}) != n_features ({len(feature_names)})."
        )

    positive_label = class_labels[1] if len(class_labels) >= 2 else class_labels[0]
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": weights,
            "abs_coefficient": np.abs(weights),
            "direction": np.where(weights >= 0, f"toward_{positive_label}", "toward_other"),
        }
    )
    return df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def random_forest_feature_importance(
    model: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Rank features by RandomForest feature_importances_."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model has no feature_importances_ (expected RandomForest).")

    importances = np.asarray(model.feature_importances_)
    if len(importances) != len(feature_names):
        raise ValueError(
            f"importance length ({len(importances)}) != n_features ({len(feature_names)})."
        )

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_top_features(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    output_path: Path,
    top_n: int = 20,
    color: str = PLOT_COLOR_LR,
) -> None:
    """Horizontal bar chart of the top-N features."""
    top = df.head(top_n).iloc[::-1]  # reverse for top-at-top in barh
    fig, ax = plt.subplots(figsize=(8, max(4.5, top_n * 0.32)))
    ax.barh(top["feature"].astype(str), top[value_col], color=color)
    ax.set_xlabel(value_col.replace("_", " "))
    ax.set_ylabel("Feature / gene")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def interpret_models(
    training_result: dict[str, Any] | None = None,
    top_n: int = 20,
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    """
    Train (if needed), compute importances, save CSVs and plots.

    Returns
    -------
    dict with keys logistic_regression, random_forest (full ranked DataFrames)
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if training_result is None:
        training_result = train_models(random_state=random_state)

    models = training_result["models"]
    preprocessed = training_result["preprocessed"]
    class_labels = training_result["class_labels"]
    feature_names = [str(n) for n in preprocessed["feature_names"]]

    lr_df = logistic_feature_importance(
        models["logistic_regression"],
        feature_names,
        class_labels,
    )
    rf_df = random_forest_feature_importance(
        models["random_forest"],
        feature_names,
    )

    lr_df.to_csv(LR_IMPORTANCE_CSV, index=False)
    rf_df.to_csv(RF_IMPORTANCE_CSV, index=False)

    positive = class_labels[1] if len(class_labels) >= 2 else "positive"
    plot_top_features(
        lr_df,
        value_col="abs_coefficient",
        title=f"Top {top_n} logistic regression features (|coef|)\n"
        f"(positive coef → toward {positive})",
        output_path=LR_IMPORTANCE_PNG,
        top_n=top_n,
        color=PLOT_COLOR_LR,
    )
    plot_top_features(
        rf_df,
        value_col="importance",
        title=f"Top {top_n} random forest features (importance)",
        output_path=RF_IMPORTANCE_PNG,
        top_n=top_n,
        color=PLOT_COLOR_RF,
    )

    return {
        "logistic_regression": lr_df,
        "random_forest": rf_df,
        "source": preprocessed["source"],
        "class_labels": class_labels,
    }


def print_interpretation_summary(result: dict[str, Any], top_n: int = 10) -> None:
    """Print top features for both models."""
    print(f"Dataset source: {result['source']}")
    print(f"Classes: {result['class_labels']}")
    print()
    print(f"Top {top_n} logistic regression features (|coefficient|):")
    for _, row in result["logistic_regression"].head(top_n).iterrows():
        print(
            f"  {row['feature']}: coef={row['coefficient']:.4f} "
            f"(|coef|={row['abs_coefficient']:.4f}, {row['direction']})"
        )
    print()
    print(f"Top {top_n} random forest features (importance):")
    for _, row in result["random_forest"].head(top_n).iterrows():
        print(f"  {row['feature']}: importance={row['importance']:.4f}")
    print()
    print(f"Saved: {LR_IMPORTANCE_CSV}")
    print(f"Saved: {RF_IMPORTANCE_CSV}")
    print(f"Saved: {LR_IMPORTANCE_PNG}")
    print(f"Saved: {RF_IMPORTANCE_PNG}")


def main() -> dict[str, Any]:
    """CLI: train models if needed, then save interpretation artifacts."""
    result = interpret_models()
    print_interpretation_summary(result)
    return result


if __name__ == "__main__":
    main()
