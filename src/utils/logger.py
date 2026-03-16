from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


_LOG_FILE = Path("reports") / "pipeline.log"
_LOGGER_NAME = "automl_pipeline"
_LOGGER: Optional[logging.Logger] = None


def get_pipeline_logger() -> logging.Logger:
    """
    Configure and return a logger for the AutoML pipeline.

    The logger writes to ``reports/pipeline.log`` and is safe to call multiple times
    without adding duplicate handlers.

    It is intended to log:
        - dataset loading
        - model training
        - evaluation results
        - model saving

    Returns:
        Configured ``logging.Logger`` instance.
    """
    global _LOGGER

    if _LOGGER is not None:
        return _LOGGER

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)

    # Avoid adding multiple handlers if called repeatedly.
    if not logger.handlers:
        # Ensure log directory exists.
        root = Path(__file__).resolve().parents[2]
        log_path = root / _LOG_FILE
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    _LOGGER = logger
    return logger

