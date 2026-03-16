from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from sklearn.preprocessing import LabelEncoder

from src.data.data_cleaner import clean_data
from src.data.data_loader import load_dataset
from src.data.data_profiler import (
    detect_feature_types,
    detect_problem_type,
    profile_data,
)
from src.features.feature_engineer import prepare_features, split_data
from src.models.model_evaluator import evaluate_models
from src.models.model_saver import save_model
from src.models.model_selector import select_best_model
from src.models.model_trainer import train_models
from src.utils.dataset_config import DATASETS
from src.utils.evaluation_report import write_evaluation_report
from src.utils.helper_functions import create_directory, print_section
from src.utils.leaderboard import update_leaderboard
from src.utils.visualization import plot_model_comparison, plot_confusion_matrix


def run_pipeline(
    dataset_path: str | Path,
    target_column: str,
    dataset_name: str | None = None,
) -> Tuple[str, float, Dict[str, Dict[str, float]]]:
    """
    Run the full AutoML pipeline on a single dataset.

    Steps:
        1. Load dataset
        2. Profile dataset
        3. Detect feature types
        4. Detect problem type
        5. Clean data
        6. Feature engineering (encoding + scaling)
        7. Train/test split
        8. Train models
        9. Evaluate models
        10. Select best model
        11. Persist artifacts (model, leaderboard, evaluation report, plots)

    Args:
        dataset_path: Path to the CSV dataset file.
        target_column: Name of the target column.
        dataset_name: Optional explicit dataset name. If not provided,
                      the dataset file stem is used.

    Returns:
        best_model_name: Name of the best-performing model.
        best_score: Score used for selection (accuracy or r2).
        scores: Full evaluation dictionary for all models.
    """
    dataset_path = Path(dataset_path)
    root = Path(__file__).resolve().parents[2]
    models_dir = create_directory(root / "models")

    if dataset_name is None:
        dataset_name = dataset_path.stem

    print_section(f"DATASET: {dataset_name}")
    print(f"File: {dataset_path}")
    print(f"Target: {target_column}")

    # 1. Load dataset
    df = load_dataset(dataset_path)

    # 2. Profile dataset
    profile = profile_data(df)
    print("\n=== Dataset Profile ===")
    print(f"Rows: {profile['rows']}")
    print(f"Columns: {profile['columns']}")
    print("Missing values per column:")
    print(profile["missing_values"])

    # 3. Detect feature types
    numerical_features, categorical_features = detect_feature_types(df)
    print("\nNumerical features:", numerical_features)
    print("Categorical features:", categorical_features)

    # 4. Detect problem type
    problem_type = detect_problem_type(df, target_column)
    print(f"\nDetected problem type: {problem_type}")

    # 5. Clean data
    df_clean = clean_data(df)

    # 6. Feature engineering (encode + scale)
    X_processed, y, _scaler = prepare_features(df_clean, target_column=target_column)

    # If it's a classification problem, ensure labels are integer-encoded for some models.
    if problem_type == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    # 7. Train/test split (80/20)
    X_train, X_test, y_train, y_test = split_data(X_processed, y)

    # 8. Train models
    trained_models = train_models(X_train, y_train, problem_type=problem_type)

    # 9. Evaluate models
    scores = evaluate_models(trained_models, X_test, y_test, problem_type=problem_type)
    print("\n=== Model Evaluation Scores ===")
    for model_name, metrics in scores.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")

    # 10. Select best model
    best_model_name, best_model, best_score = select_best_model(
        scores, trained_models, problem_type=problem_type
    )
    print(f"\nBest model: {best_model_name} (score={best_score:.4f})")

    # 11. Persist artifacts
    # 11a. Save best model
    model_file = f"{dataset_name}_{best_model_name}.joblib"
    best_model_path = save_model(best_model, models_dir / model_file)
    print(f"Best model saved to: {best_model_path}")

    # 11b. Update leaderboard
    update_leaderboard(dataset_name, scores)

    # 11c. Write evaluation report
    write_evaluation_report(dataset_name, scores, best_model_name, best_score)

    # 11d. Plots: model comparison + (for classification) confusion matrix
    try:
        comparison_metric = "accuracy" if problem_type == "classification" else "r2"
        plot_model_comparison(scores, metric=comparison_metric)
    except Exception:
        # Plotting is optional; ignore failures here.
        pass

    if problem_type == "classification":
        try:
            # Use the best model for confusion matrix.
            y_pred = best_model.predict(X_test)
            plot_confusion_matrix(y_test, y_pred)
        except Exception:
            pass

    return best_model_name, best_score, scores

