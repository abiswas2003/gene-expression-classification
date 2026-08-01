"""
Train classification models on preprocessed cancer data.

Uses preprocess_data() for stratified splits and scaling (scaler fit on train only).
Logistic regression is trained on scaled features; random forest on raw features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.preprocess import preprocess_data

RANDOM_STATE = 42


def get_model_specs(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """
    Return model constructors and which feature matrix each model uses.

    No hyperparameter tuning — defaults with fixed random_state for reproducibility.
    """
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(
                max_iter=2000,
                random_state=random_state,
            ),
            "feature_key": "scaled",  # train on X_train_scaled / X_test_scaled
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
            ),
            "feature_key": "raw",  # train on X_train / X_test (unscaled)
        },
    }


def _get_xy(
    preprocessed: dict[str, Any],
    model_name: str,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Select scaled or raw features for a model and train/test split."""
    specs = get_model_specs()
    feature_key = specs[model_name]["feature_key"]

    if feature_key == "scaled":
        X = preprocessed[f"X_{split}_scaled"]
    else:
        X = preprocessed[f"X_{split}"]

    y = preprocessed[f"y_{split}"]
    return X, y


def train_models(
    preprocessed: dict[str, Any] | None = None,
    random_state: int = RANDOM_STATE,
    **preprocess_kwargs: Any,
) -> dict[str, Any]:
    """
    Train logistic regression and random forest on the training split.

    Parameters
    ----------
    preprocessed : optional output from preprocess_data(); loaded automatically if None
    random_state : seed for reproducibility
    preprocess_kwargs : passed to preprocess_data() when preprocessed is None

    Returns
    -------
    dict with keys:
        models, preprocessed, class_labels
    """
    if preprocessed is None:
        preprocessed = preprocess_data(random_state=random_state, **preprocess_kwargs)

    # Sorted labels keep metrics and plots consistent across models
    class_labels = sorted(preprocessed["y_train"].unique().tolist())

    trained: dict[str, Any] = {}
    specs = get_model_specs(random_state=random_state)

    for model_name, spec in specs.items():
        # Step 1: select the correct feature matrix (scaled vs raw)
        X_train, y_train = _get_xy(preprocessed, model_name, split="train")

        # Step 2: clone a fresh estimator and fit on training data only
        estimator = spec["estimator"]
        estimator.fit(X_train, y_train)
        trained[model_name] = estimator

    return {
        "models": trained,
        "preprocessed": preprocessed,
        "class_labels": class_labels,
    }


def print_training_summary(result: dict[str, Any]) -> None:
    """Print a short summary after training."""
    preprocessed = result["preprocessed"]
    print(f"Dataset source: {preprocessed['source']}")
    print(f"Train samples: {preprocessed['X_train'].shape[0]}")
    print(f"Test samples:  {preprocessed['X_test'].shape[0]}")
    print(f"Features:      {len(preprocessed['feature_names'])}")
    print(f"Classes:       {result['class_labels']}")
    print("Trained models:")
    for name in result["models"]:
        feature_type = get_model_specs()[name]["feature_key"]
        print(f"  - {name} ({feature_type} features)")


def main() -> dict[str, Any]:
    """CLI entry point: preprocess, train models, print summary."""
    result = train_models()
    print_training_summary(result)
    return result


if __name__ == "__main__":
    main()
