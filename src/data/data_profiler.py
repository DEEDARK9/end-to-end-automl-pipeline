import pandas as pd
from pandas import DataFrame, Series


def profile_data(df: DataFrame) -> dict:
    """
    Generate a basic profile of a pandas DataFrame.

    The profile includes:
        - number of rows
        - number of columns
        - missing values per column
        - column data types
        - basic statistics from ``df.describe()``

    Args:
        df: Input pandas DataFrame to profile.

    Returns:
        A dictionary containing dataset profile information.
    """
    profile: dict[str, object] = {}

    profile["rows"] = df.shape[0]
    profile["columns"] = df.shape[1]
    profile["missing_values"] = df.isnull().sum()
    profile["data_types"] = df.dtypes
    profile["describe"] = df.describe(include="all")

    return profile

def detect_feature_types(df: DataFrame) -> tuple[list[str], list[str]]:
    """
    Automatically detect numerical and categorical feature columns.

    Numerical features:
        - Columns with any numeric dtype (int, float, etc.).

    Categorical features:
        - Columns with object or category dtype.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A tuple of two lists:
            - numerical_features: list of numeric column names.
            - categorical_features: list of categorical column names.
    """
    numerical_features = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object", "category"]).columns.tolist()

    return numerical_features, categorical_features

def detect_problem_type(df: DataFrame, target_column: str) -> str:
    """
    Detect whether the supervised learning problem is classification or regression.

    Rules:
        1. If the target column is categorical (object or category dtype) → classification.
        2. Else, if the target has fewer than 20 unique values          → classification.
        3. Otherwise                                                     → regression.

    Args:
        df: Input pandas DataFrame containing the target column.
        target_column: Name of the target column in ``df``.

    Returns:
        A string: either ``"classification"`` or ``"regression"``.
    """
    target_series = df[target_column]

    # Rule 1: Categorical dtype implies a classification problem.
    if target_series.dtype in ("object", "category"):
        return "classification"

    # Rule 2: Small number of unique values suggests discrete classes.
    if target_series.nunique(dropna=True) < 20:
        return "classification"

    # Rule 3: Otherwise, treat it as a regression task.
    return "regression"