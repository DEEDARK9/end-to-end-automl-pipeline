from __future__ import annotations

from typing import Tuple

import pandas as pd
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_features(df: DataFrame, target_column: str) -> Tuple[pd.DataFrame, Series, StandardScaler]:
    """
    Prepare features and target for machine learning.

    Steps:
        1. Separate features (X) and target (y).
        2. One-hot encode categorical feature columns.
        3. Scale numerical feature columns using StandardScaler.

    Args:
        df: Input pandas DataFrame.
        target_column: Name of the target column in ``df``.

    Returns:
        X_processed: Transformed feature matrix as a pandas DataFrame.
        y: Target values as a pandas Series.
        scaler: Fitted StandardScaler instance for numerical features.
    """
    # 1. Separate target and features.
    y: Series = df[target_column]
    X: DataFrame = df.drop(columns=[target_column])

    # Identify numeric and categorical feature columns.
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Define the transformers for each type of feature.
    scaler = StandardScaler()
    numeric_transformer = scaler  # we also return this fitted instance

    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # ColumnTransformer applies the right transformation to each subset of columns.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Fit the transformers and transform the features matrix.
    X_array = preprocessor.fit_transform(X)

    # Build column names for the transformed DataFrame for better traceability.
    numeric_feature_names = numeric_features
    categorical_feature_names = []
    if categorical_features:
        # Get generated feature names from the one-hot encoder.
        ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
        categorical_feature_names = ohe.get_feature_names_out(categorical_features).tolist()

    feature_names = numeric_feature_names + categorical_feature_names
    X_processed = pd.DataFrame(X_array, columns=feature_names, index=X.index)

    return X_processed, y, scaler


def split_data(
    X: pd.DataFrame,
    y: Series,
    test_size: float = 0.2,
    random_state: int | None = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Series, Series]:
    """
    Split feature matrix and target vector into train and test sets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of the dataset to include in the test split.
                   Defaults to 0.2 (i.e. 80/20 train/test split).
        random_state: Random seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test in that order.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=None,
    )

    return X_train, X_test, y_train, y_test