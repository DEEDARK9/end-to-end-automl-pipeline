from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas import DataFrame


REPORT_PATH = Path("reports") / "eda_report.txt"


def generate_eda_report(df: DataFrame) -> Path:
    """
    Generate a simple text-based EDA report for a pandas DataFrame.

    The report includes:
        1. Dataset shape.
        2. Missing value summary.
        3. Data types.
        4. Correlation matrix (numeric columns).
        5. Summary statistics (describe(include="all")).

    The report is saved to ``reports/eda_report.txt`` (path is resolved
    relative to the project root).

    Args:
        df: Input pandas DataFrame.

    Returns:
        The Path to the saved EDA report.
    """
    root = Path(__file__).resolve().parents[2]
    report_path = root / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    # 1. Dataset shape
    lines.append("=== Exploratory Data Analysis Report ===")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append("----------------")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append("")

    # 2. Missing value summary
    lines.append("2. Missing Value Summary")
    lines.append("------------------------")
    lines.append(df.isnull().sum().to_string())
    lines.append("")

    # 3. Data types
    lines.append("3. Data Types")
    lines.append("-------------")
    lines.append(df.dtypes.to_string())
    lines.append("")

    # 4. Correlation matrix (numeric only)
    lines.append("4. Correlation Matrix (numeric columns)")
    lines.append("--------------------------------------")
    numeric_df = df.select_dtypes(include=["number"])
    if not numeric_df.empty:
        lines.append(numeric_df.corr().to_string())
    else:
        lines.append("No numeric columns available for correlation matrix.")
    lines.append("")

    # 5. Summary statistics
    lines.append("5. Summary Statistics")
    lines.append("---------------------")
    # Use describe(include="all") to capture categorical as well.
    summary = df.describe(include="all", datetime_is_numeric=True)
    lines.append(summary.to_string())
    lines.append("")

    report_text = "\n".join(lines)
    report_path.write_text(report_text, encoding="utf-8")

    return report_path

