from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def _evaluate_classification(model, X_test: ArrayLike, y_test: ArrayLike) -> Dict[str, float]:
    """Compute standard classification metrics for a single model."""
    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }


def _evaluate_regression(model, X_test: ArrayLike, y_test: ArrayLike) -> Dict[str, float]:
    """Compute standard regression metrics for a single model."""
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    # sklearn 1.8 removed the `squared` parameter from mean_squared_error;
    # compute RMSE manually for compatibility.
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def evaluate_models(
    models: Mapping[str, object],
    X_test: ArrayLike,
    y_test: ArrayLike,
    problem_type: str,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate a collection of trained models on the given test set.

    Args:
        models: Mapping from model name to trained model instance.
        X_test: Test feature matrix.
        y_test: Test target vector.
        problem_type: Either ``"classification"`` or ``"regression"``.

    Returns:
        A dictionary mapping model names to dictionaries of metric scores.

    Raises:
        ValueError: If ``problem_type`` is not supported.
    """
    problem_type = problem_type.lower()

    results: Dict[str, Dict[str, float]] = {}

    for name, model in models.items():
        if problem_type == "classification":
            results[name] = _evaluate_classification(model, X_test, y_test)
        elif problem_type == "regression":
            results[name] = _evaluate_regression(model, X_test, y_test)
        else:
            raise ValueError(f"Unsupported problem_type: {problem_type!r}")

    return results