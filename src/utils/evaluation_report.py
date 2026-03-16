from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping


REPORT_PATH = Path("reports") / "evaluation_summary.txt"


def write_evaluation_report(
    dataset_name: str,
    scores: Mapping[str, Dict[str, float]],
    best_model_name: str,
    best_score: float,
) -> Path:
    """
    Generate and append a text report summarizing model evaluation results.

    Args:
        dataset_name: Name of the dataset evaluated.
        scores: Mapping from model name to a dictionary of metric scores.
        best_model_name: Name of the best-performing model.
        best_score: Score used to select the best model.

    Returns:
        Path to the evaluation summary report.
    """
    root = Path(__file__).resolve().parents[2]
    report_path = root / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("=" * 80)
    lines.append(f"Dataset: {dataset_name}")
    lines.append("-" * 80)

    # Models evaluated and their metrics.
    lines.append("Models evaluated and metrics:")
    for model_name, metrics in scores.items():
        lines.append(f"  - {model_name}:")
        for metric_name, value in metrics.items():
            lines.append(f"      {metric_name}: {value:.4f}")

    lines.append("")
    lines.append(f"Best model: {best_model_name}")
    lines.append(f"Best score: {best_score:.4f}")
    lines.append("")

    with report_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return report_path
