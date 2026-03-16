from __future__ import annotations

from pathlib import Path

import joblib


def save_model(model, file_path: str | Path) -> Path:
    """
    Save a trained machine learning model to disk using joblib.

    If the target directory does not exist, it is created automatically.

    Args:
        model: Trained model object to persist.
        file_path: Destination file path for the serialized model.

    Returns:
        The Path where the model was saved.
    """
    path = Path(file_path)

    # Ensure the parent directory exists.
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

    # Persist the model to disk.
    joblib.dump(model, path)

    return path

