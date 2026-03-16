from __future__ import annotations

from typing import Tuple

import pandas as pd
from pandas import DataFrame


def _split_numeric_categorical(df: DataFrame) -> Tuple[pd.Index, pd.Index]:
    """
    Split DataFrame columns into numeric and categorical indices.

    Numeric: any dtype recognized by pandas as number.
    Categorical: object or category dtypes.
    """
    numeric_cols = df.select_dtypes(include=["number"]).columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    return numeric_cols, categorical_cols


def clean_data(df: DataFrame) -> DataFrame:
    """
    Clean a pandas DataFrame for downstream AutoML tasks.

    Steps:
        1. Remove duplicate rows.
        2. Fill missing values:
           - Numeric columns with median.
           - Categorical columns with most frequent value (mode).

    Args:
        df: Input pandas DataFrame to clean.

    Returns:
        A new, cleaned DataFrame.
    """
    # Work on a copy to avoid mutating the original DataFrame unexpectedly.
    cleaned = df.copy()

    # 1. Remove duplicate rows.
    cleaned = cleaned.drop_duplicates()

    # 2. Handle missing values by column type.
    numeric_cols, categorical_cols = _split_numeric_categorical(cleaned)

    # Fill numeric columns with median.
    if len(numeric_cols) > 0:
        numeric_medians = cleaned[numeric_cols].median()
        cleaned[numeric_cols] = cleaned[numeric_cols].fillna(numeric_medians)

    # Fill categorical columns with mode (most frequent value) per column.
    if len(categorical_cols) > 0:
        modes = cleaned[categorical_cols].mode(dropna=True).iloc[0]
        cleaned[categorical_cols] = cleaned[categorical_cols].fillna(modes)

    return cleaned