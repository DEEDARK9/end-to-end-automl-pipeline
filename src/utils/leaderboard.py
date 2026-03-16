from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import pandas as pd


LEADERBOARD_PATH = Path("reports") / "model_leaderboard.csv"


def update_leaderboard(dataset_name: str, scores: Mapping[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Update the model leaderboard CSV with results from a dataset run.

    Args:
        dataset_name: Name of the dataset these scores belong to.
        scores: Mapping of model name -> metric dictionary (e.g. {"accuracy": 0.9, ...}).

    Returns:
        The full updated leaderboard as a pandas DataFrame.
    """
    # 1) Convert results into a DataFrame (one row per model).
    results_df = pd.DataFrame.from_dict(scores, orient="index").reset_index()
    results_df = results_df.rename(columns={"index": "model_name"})

    # 2) Add dataset name column.
    results_df.insert(0, "dataset_name", dataset_name)

    # 3) Append results to the leaderboard file (create directories/file if needed).
    leaderboard_path = Path(__file__).resolve().parents[2] / LEADERBOARD_PATH
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)

    if leaderboard_path.exists():
        existing = pd.read_csv(leaderboard_path)
        updated = pd.concat([existing, results_df], ignore_index=True)
    else:
        updated = results_df

    updated.to_csv(leaderboard_path, index=False)
    return updated

