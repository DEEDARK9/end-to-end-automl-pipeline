from __future__ import annotations

from typing import Dict, Mapping, Tuple


def select_best_model(
    scores: Mapping[str, Dict[str, float]],
    models: Mapping[str, object],
    problem_type: str,
) -> Tuple[str, object, float]:
    """
    Select the best-performing model given evaluation scores.

    For classification:
        - Uses the highest ``accuracy`` score.

    For regression:
        - Uses the highest ``r2`` score.

    Args:
        scores: Mapping from model name to a dictionary of metric scores
                (as produced by the evaluation step).
        models: Mapping from model name to trained model instances.
        problem_type: Either ``"classification"`` or ``"regression"``.

    Returns:
        best_model_name: Name of the best model.
        best_model_object: The corresponding trained model instance.
        best_score: The score used for selection (accuracy or r2).

    Raises:
        ValueError: If ``problem_type`` is not supported or no models are provided.
    """
    if not scores or not models:
        raise ValueError("scores and models must be non-empty.")

    problem_type = problem_type.lower()

    if problem_type == "classification":
        metric_key = "accuracy"
    elif problem_type == "regression":
        metric_key = "r2"
    else:
        raise ValueError(f"Unsupported problem_type: {problem_type!r}")

    best_model_name: str | None = None
    best_score: float = float("-inf")

    for name, metric_dict in scores.items():
        if metric_key not in metric_dict:
            # Skip models that do not have the required metric.
            continue

        score = metric_dict[metric_key]
        if score > best_score:
            best_score = score
            best_model_name = name

    if best_model_name is None:
        raise ValueError(f"No models contained the required metric key: {metric_key!r}")

    best_model_object = models[best_model_name]
    return best_model_name, best_model_object, best_score

