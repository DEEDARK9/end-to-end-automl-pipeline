from pathlib import Path

from src.pipeline.pipeline import run_pipeline
from src.utils.dataset_config import DATASETS


def main() -> None:
    root = Path(__file__).resolve().parent

    for dataset_key, cfg in DATASETS.items():
        dataset_name = cfg["dataset_name"]
        file_name = cfg["file_name"]
        target_column = cfg["target_column"]

        print("\n" + "=" * 80)
        print(f"DATASET: {dataset_name}")
        print(f"File: {file_name}")
        print(f"Target: {target_column}")
        print("=" * 80)

        try:
            dataset_path = root / "data" / "raw" / file_name
            best_model_name, best_score, _scores = run_pipeline(
                dataset_path=dataset_path,
                target_column=target_column,
                dataset_name=dataset_name,
            )
            print(f"\nPipeline finished for dataset '{dataset_name}'.")
            print(f"Best model: {best_model_name} (score={best_score:.4f})")

        except FileNotFoundError as e:
            print(f"\nSkipped (file not found): {e}")
        except KeyError as e:
            print(f"\nSkipped (bad dataset config): missing key {e}")
        except Exception as e:
            print(f"\nFailed on dataset '{dataset_name}': {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()