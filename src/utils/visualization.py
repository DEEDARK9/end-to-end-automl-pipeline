from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:  # handled at runtime when plotting is called
    plt = None  # type: ignore[assignment]
    sns = None  # type: ignore[assignment]


_PLOTS_DIR = Path("reports") / "plots"


def _resolve_plots_dir() -> Path:
    """Resolve and ensure the reports/plots directory exists."""
    root = Path(__file__).resolve().parents[2]
    plots_dir = root / _PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_plot_libs() -> None:
    if plt is None or sns is None:
        raise ImportError(
            "matplotlib and seaborn are required for plotting. "
            "Install them with `py -3 -m pip install matplotlib seaborn`."
        )


def plot_feature_importance(model, feature_names: Sequence[str]) -> Path:
    """
    Plot and save feature importance for models that expose importance or coefficients.

    Supported model attributes (checked in order):
        - feature_importances_
        - coef_ (absolute value used for ranking)
    """
    _require_plot_libs()

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(getattr(model, "feature_importances_"), dtype=float)
        title = "Feature Importance"
    elif hasattr(model, "coef_"):
        coef = np.asarray(getattr(model, "coef_"), dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        title = "Feature Importance (|coefficients|)"
    else:
        raise ValueError("Model does not provide feature importances or coefficients.")

    if len(importances) != len(feature_names):
        raise ValueError(
            f"Length mismatch: got {len(importances)} importances but "
            f"{len(feature_names)} feature_names."
        )

    plots_dir = _resolve_plots_dir()
    out_path = plots_dir / f"feature_importance_{_timestamp()}.png"

    order = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in order]
    sorted_importances = importances[order]

    plt.figure(figsize=(10, max(4, min(18, 0.25 * len(sorted_names) + 2))))
    sns.barplot(x=sorted_importances, y=sorted_names, orient="h")
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return out_path


def plot_confusion_matrix(y_true, y_pred) -> Path:
    """
    Plot and save a confusion matrix heatmap.
    """
    _require_plot_libs()

    cm = confusion_matrix(y_true, y_pred)

    plots_dir = _resolve_plots_dir()
    out_path = plots_dir / f"confusion_matrix_{_timestamp()}.png"

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return out_path


def plot_model_comparison(
    scores: Mapping[str, Mapping[str, float]],
    metric: str | None = None,
) -> Path:
    """
    Visualize model comparison as a bar chart.

    Args:
        scores: Mapping of model_name -> metrics dict (e.g. {\"accuracy\": 0.9, ...}).
        metric: Metric name to plot. If None, selects the first metric key found.

    Returns:
        Path to the saved plot: ``reports/plots/model_comparison.png``.
    """
    _require_plot_libs()

    if not scores:
        raise ValueError("scores must be non-empty.")

    df = pd.DataFrame.from_dict(scores, orient="index")
    df.index.name = "model_name"
    df = df.reset_index()

    if metric is None:
        metric_candidates = [c for c in df.columns if c != "model_name"]
        if not metric_candidates:
            raise ValueError("scores must contain at least one metric per model.")
        metric = metric_candidates[0]

    if metric not in df.columns:
        raise ValueError(f"Metric {metric!r} not found in scores. Available: {list(df.columns)}")

    df = df.sort_values(metric, ascending=False)

    plots_dir = _resolve_plots_dir()
    out_path = plots_dir / "model_comparison.png"

    plt.figure(figsize=(10, max(4, 0.35 * len(df) + 2)))
    sns.barplot(data=df, x=metric, y="model_name", orient="h")
    plt.title(f"Model Comparison ({metric})")
    plt.xlabel(metric)
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return out_path

