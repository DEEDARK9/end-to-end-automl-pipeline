from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

# Suppress the XGBoost warning about `use_label_encoder` being unused.
# Newer XGBoost versions no longer accept/use this parameter, but some internal
# paths still emit a warning when fitting with string labels.
warnings.filterwarnings("ignore", message=".*use_label_encoder.*")

from xgboost import XGBClassifier, XGBRegressor


def _build_classification_models() -> Dict[str, object]:
    """Create untrained classification model instances."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest_classifier": RandomForestClassifier(),
        # In newer versions of XGBoost, `use_label_encoder` is deprecated/unused.
        # We pass only the desired XGBoost parameters to avoid warnings.
        "xgboost_classifier": XGBClassifier(eval_metric="logloss"),
    }


def _build_regression_models() -> Dict[str, object]:
    """Create untrained regression model instances."""
    return {
        "linear_regression": LinearRegression(),
        "random_forest_regressor": RandomForestRegressor(),
        "xgboost_regressor": XGBRegressor(),
    }


def train_models(
    X_train: ArrayLike,
    y_train: ArrayLike,
    problem_type: str,
) -> Dict[str, object]:
    """
    Train a collection of models for the specified problem type.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        problem_type: Either ``"classification"`` or ``"regression"``.

    Returns:
        A dictionary mapping model names to their trained instances.

    Raises:
        ValueError: If ``problem_type`` is not supported.
    """
    problem_type = problem_type.lower()

    if problem_type == "classification":
        models = _build_classification_models()
    elif problem_type == "regression":
        models = _build_regression_models()
    else:
        raise ValueError(f"Unsupported problem_type: {problem_type!r}")

    trained_models: Dict[str, object] = {}
    for name, model in models.items():
        fitted = model.fit(X_train, y_train)
        trained_models[name] = fitted

    return trained_models