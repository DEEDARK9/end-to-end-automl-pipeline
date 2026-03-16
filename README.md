# Automated Data Scientist System (AutoML Pipeline)

This project implements a modular AutoML pipeline for tabular datasets. It loads raw CSV data, profiles and cleans it, engineers features, trains and evaluates multiple models, selects the best model, and saves artifacts such as trained models, reports, and plots.

## Project Structure

- `data/`
  - `raw/` – original CSV datasets (e.g. Titanic, Iris, Adult Income, Credit Fraud, House Prices, Wine Quality)
  - `processed/` – (optional) cleaned / transformed datasets
- `notebooks/`
  - Jupyter notebooks for exploratory data analysis and experiments
- `src/`
  - `data/` – loading, profiling, and cleaning (`data_loader`, `data_profiler`, `data_cleaner`)
  - `features/` – feature engineering and train/test split (`feature_engineer`)
  - `models/` – training, evaluation, selection, and saving (`model_trainer`, `model_evaluator`, `model_selector`, `model_saver`)
  - `pipeline/` – reusable `run_pipeline` orchestration function
  - `utils/` – configs, helpers, logging, leaderboard, visualization, EDA and evaluation reports
- `models/` – trained models saved as `.joblib`
- `reports/` – model leaderboard, evaluation summaries, logs, plots
- `main.py` – CLI entry point that runs the pipeline for all configured datasets
- `requirements.txt` – Python dependencies

## Running the Pipeline

1. Install dependencies (from the project root):

```bash
pip install -r requirements.txt
```

2. Place raw CSV datasets under `data/raw/` with file names matching `src/utils/dataset_config.py`.

3. Run the multi-dataset pipeline:

```bash
python main.py
```

This will:

- Run the AutoML pipeline for each dataset in `DATASETS`
- Save best models under `models/`
- Update `reports/model_leaderboard.csv` and `reports/evaluation_summary.txt`
- Generate plots under `reports/plots/` (if plotting dependencies are available)

## Running Programmatically on a Custom Dataset

Instead of using the automated `main.py` script for all predefined datasets, you can easily run the pipeline for any single custom CSV file:

```python
from pathlib import Path
from src.pipeline.pipeline import run_pipeline

# 1. Provide the path to your custom CSV file
dataset_path = Path("data/raw/my_custom_data.csv")

# 2. Run the pipeline by specifying the target column
best_model, best_score, all_scores = run_pipeline(
    dataset_path=dataset_path,
    target_column="Purchase_Status",  # Replace with your actual target column name
    dataset_name="my_custom_dataset"  # Optional: used for naming the saved model and tracking in reports
)

print(f"Best model found: {best_model} (Score: {best_score:.4f})")
```
