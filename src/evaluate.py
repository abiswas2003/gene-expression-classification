"""
Evaluate trained classifiers and save metrics, confusion matrices, and ROC plots.

Runs 5-fold stratified cross-validation on the training set and reports
held-out test metrics. Scaler is fit on train only (via preprocess_data).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.train_models import RANDOM_STATE, _get_xy, get_model_specs, train_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

METRICS_CSV = RESULTS_DIR / "model_metrics.csv"
LR_CONFUSION_PNG = RESULTS_DIR / "logistic_confusion_matrix.png"
RF_CONFUSION_PNG = RESULTS_DIR / "random_forest_confusion_matrix.png"
ROC_CURVE_PNG = RESULTS_DIR / "roc_curve.png"

# Match dashboard blush / rose palette
PLOT_PALETTE = {"logistic_regression": "#D65A8F", "random_forest": "#9B7EC8"}


def _positive_class(class_labels: list) -> Any:
    """Use the second sorted label as the positive class for ROC metrics."""
    if len(class_labels) != 2:
        raise ValueError("This pipeline expects binary classification.")
    return class_labels[1]


def compute_test_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    class_labels: list,
) -> dict[str, float]:
    """Compute metrics with positive class = second sorted label."""
    positive_label = _positive_class(class_labels)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "roc_auc": roc_auc_score(
            (y_true == positive_label).astype(int),
            y_score,
        ),
    }


def run_cross_validation(
    model_name: str,
    preprocessed: dict[str, Any],
    class_labels: list,
    random_state: int = RANDOM_STATE,
    n_splits: int = 5,
) -> dict[str, float]:
    """
    5-fold stratified CV on the training set (test set is never used here).

    Returns mean and std for each metric across folds.
    """
    X_train, y_train = _get_xy(preprocessed, model_name, split="train")
    specs = get_model_specs(random_state=random_state)
    estimator = clone(specs[model_name]["estimator"])
    positive_label = _positive_class(class_labels)

    # String labels need an explicit pos_label (sklearn defaults to 1)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=positive_label, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=positive_label, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=positive_label, zero_division=0),
        "roc_auc": "roc_auc",
    }

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_results = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    summary: dict[str, float] = {}
    for metric in scoring:
        scores = cv_results[f"test_{metric}"]
        summary[f"{metric}_mean"] = float(np.nanmean(scores))
        summary[f"{metric}_std"] = float(np.nanstd(scores))
    return summary


def evaluate_models(
    training_result: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Evaluate both models on the test set and via 5-fold CV on train.

    Returns
    -------
    metrics DataFrame and the training_result dict
    """
    if training_result is None:
        training_result = train_models(random_state=random_state)

    models = training_result["models"]
    preprocessed = training_result["preprocessed"]
    class_labels = training_result["class_labels"]
    positive_label = _positive_class(class_labels)
    positive_index = class_labels.index(positive_label)

    rows: list[dict[str, Any]] = []

    for model_name, estimator in models.items():
        # --- Held-out test evaluation (no training on test data) ---
        X_test, y_test = _get_xy(preprocessed, model_name, split="test")
        y_pred = estimator.predict(X_test)
        y_proba = estimator.predict_proba(X_test)[:, positive_index]

        test_metrics = compute_test_metrics(y_test, y_pred, y_proba, class_labels)
        rows.append({"model": model_name, "split": "test", **test_metrics})

        # --- 5-fold stratified CV on training data only ---
        cv_summary = run_cross_validation(
            model_name,
            preprocessed,
            class_labels,
            random_state=random_state,
        )
        rows.append(
            {
                "model": model_name,
                "split": "cv_mean",
                "accuracy": cv_summary["accuracy_mean"],
                "precision": cv_summary["precision_mean"],
                "recall": cv_summary["recall_mean"],
                "f1": cv_summary["f1_mean"],
                "roc_auc": cv_summary["roc_auc_mean"],
            }
        )
        rows.append(
            {
                "model": model_name,
                "split": "cv_std",
                "accuracy": cv_summary["accuracy_std"],
                "precision": cv_summary["precision_std"],
                "recall": cv_summary["recall_std"],
                "f1": cv_summary["f1_std"],
                "roc_auc": cv_summary["roc_auc_std"],
            }
        )

    metrics_df = pd.DataFrame(rows)
    return metrics_df, training_result


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    class_labels: list,
    title: str,
    output_path: Path,
) -> None:
    """Save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="RdPu",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    training_result: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot ROC curves for both models on the held-out test set."""
    models = training_result["models"]
    preprocessed = training_result["preprocessed"]
    class_labels = training_result["class_labels"]
    positive_label = _positive_class(class_labels)
    positive_index = class_labels.index(positive_label)

    fig, ax = plt.subplots(figsize=(6, 5))

    for model_name, estimator in models.items():
        X_test, y_test = _get_xy(preprocessed, model_name, split="test")
        y_score = estimator.predict_proba(X_test)[:, positive_index]
        y_binary = (y_test == positive_label).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, y_score)
        auc = roc_auc_score(y_binary, y_score)
        label = model_name.replace("_", " ").title()
        ax.plot(
            fpr,
            tpr,
            label=f"{label} (AUC = {auc:.3f})",
            color=PLOT_PALETTE.get(model_name, None),
            linewidth=2,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#9A8494", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_artifacts(
    training_result: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Full evaluation pipeline: metrics CSV, confusion matrices, ROC plot.

    Returns the metrics DataFrame.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df, training_result = evaluate_models(training_result, random_state=random_state)
    metrics_df.to_csv(METRICS_CSV, index=False)

    models = training_result["models"]
    preprocessed = training_result["preprocessed"]
    class_labels = training_result["class_labels"]

    # Confusion matrices on held-out test data
    lr = models["logistic_regression"]
    X_test_lr, y_test = _get_xy(preprocessed, "logistic_regression", split="test")
    plot_confusion_matrix(
        y_test,
        lr.predict(X_test_lr),
        class_labels,
        "Logistic Regression — Test Confusion Matrix",
        LR_CONFUSION_PNG,
    )

    rf = models["random_forest"]
    X_test_rf, y_test_rf = _get_xy(preprocessed, "random_forest", split="test")
    plot_confusion_matrix(
        y_test_rf,
        rf.predict(X_test_rf),
        class_labels,
        "Random Forest — Test Confusion Matrix",
        RF_CONFUSION_PNG,
    )

    plot_roc_curves(training_result, ROC_CURVE_PNG)

    return metrics_df


def print_evaluation_summary(metrics_df: pd.DataFrame) -> None:
    """Print test-set metrics for both models."""
    test_df = metrics_df[metrics_df["split"] == "test"]
    print("Test-set metrics:")
    for _, row in test_df.iterrows():
        print(
            f"  {row['model']}: "
            f"accuracy={row['accuracy']:.3f}, "
            f"precision={row['precision']:.3f}, "
            f"recall={row['recall']:.3f}, "
            f"f1={row['f1']:.3f}, "
            f"roc_auc={row['roc_auc']:.3f}"
        )
    print(f"\nSaved metrics to: {METRICS_CSV}")
    print(f"Saved confusion matrices to: {LR_CONFUSION_PNG}, {RF_CONFUSION_PNG}")
    print(f"Saved ROC curve to: {ROC_CURVE_PNG}")


def main() -> pd.DataFrame:
    """CLI entry point: train, evaluate, interpret, and save all result files."""
    from src.interpret import interpret_models, print_interpretation_summary
    from src.train_models import train_models

    # Train once, then reuse for evaluation + interpretation (no double training).
    training_result = train_models()
    metrics_df = save_evaluation_artifacts(training_result=training_result)
    print_evaluation_summary(metrics_df)

    print()
    interpretation = interpret_models(training_result=training_result)
    print_interpretation_summary(interpretation)
    return metrics_df


if __name__ == "__main__":
    main()
