from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas import DataFrame


def create_directory(path: str | Path) -> Path:
    """
    Ensure that a directory exists; create it (and parents) if necessary.

    Args:
        path: Directory path to create/ensure.

    Returns:
        The directory path as a ``Path`` object.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_dataframe(df: DataFrame, file_path: str | Path) -> Path:
    """
    Save a pandas DataFrame to CSV.

    Ensures the parent directory exists before writing.

    Args:
        df: DataFrame to save.
        file_path: Destination CSV file path.

    Returns:
        The path to the saved CSV file.
    """
    path = Path(file_path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False)
    return path


def print_section(title: str) -> None:
    """
    Print a formatted section header in the console.

    Args:
        title: Section title text.
    """
    line = "=" * max(40, len(title) + 4)
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}")

