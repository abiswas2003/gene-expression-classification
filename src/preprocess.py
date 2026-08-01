"""
Preprocess cancer classification data for modeling.

Loads data via load_data.py, performs stratified train/test split, and
standardizes features with StandardScaler (fit on training data only).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.load_data import load_data


def load_dataset(**kwargs: Any) -> dict[str, Any]:
    """Load the project dataset (Golub leukemia or sklearn fallback)."""
    return load_data(**kwargs)


def split_features_labels(data: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target vector y from a load_data() result.

    Returns
    -------
    X : DataFrame (n_samples, n_features)
    y : Series of class labels
    """
    return data["X"], data["y"]


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split preserving class proportions.

    Parameters
    ----------
    X : feature matrix
    y : class labels
    test_size : fraction held out for testing (default 0.2)
    random_state : random seed for reproducibility

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def standardize_features(
    X_train: pd.DataFrame | np.ndarray,
    X_test: pd.DataFrame | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, StandardScaler]:
    """
    Z-score standardize features using training-set mean and std.

    The scaler is fit on X_train only to avoid leaking test-set statistics.

    Parameters
    ----------
    X_train : training features
    X_test : optional test features to transform with the same scaler

    Returns
    -------
    X_train_scaled, X_test_scaled (None if X_test not provided), fitted scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    if X_test is None:
        return X_train_scaled, None, scaler

    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def preprocess_data(
    test_size: float = 0.2,
    random_state: int = 42,
    **load_kwargs: Any,
) -> dict[str, Any]:
    """
    End-to-end preprocessing: load → split → standardize.

    Returns
    -------
    dict with raw and scaled train/test splits plus metadata:
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled, scaler,
        feature_names, target_names, source
    """
    data = load_dataset(**load_kwargs)
    X, y = split_features_labels(data)
    X_train, X_test, y_train, y_test = create_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    X_train_scaled, X_test_scaled, scaler = standardize_features(X_train, X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "scaler": scaler,
        "feature_names": data["feature_names"],
        "target_names": data["target_names"],
        "source": data["source"],
    }


def print_preprocess_summary(result: dict[str, Any]) -> None:
    """Print shapes and class balance after preprocessing."""
    print(f"Dataset source: {result['source']}")
    print(f"X_train shape: {result['X_train'].shape}")
    print(f"X_test shape:  {result['X_test'].shape}")
    print(f"Features:      {len(result['feature_names'])}")
    print("Train class balance:")
    for label, count in result["y_train"].value_counts().sort_index().items():
        print(f"  {label}: {count}")
    print("Test class balance:")
    for label, count in result["y_test"].value_counts().sort_index().items():
        print(f"  {label}: {count}")
    print("Scaled train mean (first 5 features):", np.round(result["X_train_scaled"].mean(axis=0)[:5], 4))
    print("Scaled train std  (first 5 features):", np.round(result["X_train_scaled"].std(axis=0)[:5], 4))


def main() -> None:
    """CLI entry point: run preprocessing and print a summary."""
    result = preprocess_data()
    print_preprocess_summary(result)


if __name__ == "__main__":
    main()
