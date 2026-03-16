from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas import DataFrame

def load_dataset(file_path: str | Path) -> DataFrame:
    """
    Load a dataset from a CSV file into a pandas DataFrame.

    Args:
        file_path: Path to the CSV file.

    Returns:
        A pandas DataFrame containing the dataset.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        pd.errors.EmptyDataError / pd.errors.ParserError: If the CSV is empty or malformed.
    """
    path = Path(file_path)
    if not path.exists():
        # Explicitly raise with a clear message (instead of relying on pandas' IO error).
        raise FileNotFoundError(f"CSV file not found: {path}")

    # Let pandas handle CSV parsing; propagate parse/format errors to the caller.
    return pd.read_csv(path)
 