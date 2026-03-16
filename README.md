# 🧠 Automated Data Scientist — End-to-End AutoML Pipeline

A **modular, production-ready AutoML system** that automates the entire machine learning workflow — from raw CSV ingestion to trained model download — with a beautiful **Streamlit dashboard** for zero-code interaction.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-006600)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📤 **One-Click Upload** | Upload any CSV dataset and instantly explore it |
| 🔍 **Auto Profiling** | Automatic detection of numerical/categorical features and problem type (classification vs regression) |
| 🧹 **Smart Cleaning** | Handles missing values (median/mode) and removes duplicates automatically |
| 🛠️ **Feature Engineering** | One-hot encoding for categoricals, StandardScaler for numericals |
| 🤖 **Multi-Model Training** | Trains Logistic/Linear Regression, Random Forest, and XGBoost in parallel |
| 🏆 **Auto Selection** | Picks the best model based on accuracy (classification) or R² (regression) |
| 📊 **Rich Visualizations** | Correlation heatmaps, feature distributions, model comparison charts, confusion matrices, feature importance |
| 💾 **Download Everything** | Export cleaned dataset, processed dataset, and trained model (.joblib) |
| 🌙 **Dark/Light Theme** | Toggle between dark and light mode in the dashboard |

---

## 📁 Project Structure

```
automated-data-scientist/
├── app/
│   └── streamlit_app.py          # Streamlit dashboard (7 pages)
├── data/
│   └── raw/                      # Place raw CSV datasets here
├── src/
│   ├── data/
│   │   ├── data_loader.py        # CSV loading
│   │   ├── data_profiler.py      # Profiling, feature detection, problem type detection
│   │   └── data_cleaner.py       # Missing value handling, duplicate removal
│   ├── features/
│   │   └── feature_engineer.py   # Encoding, scaling, train/test split
│   ├── models/
│   │   ├── model_trainer.py      # Model training (LogReg, RF, XGBoost)
│   │   ├── model_evaluator.py    # Metric computation (accuracy, F1, MAE, RMSE, R²)
│   │   ├── model_selector.py     # Best model selection
│   │   └── model_saver.py        # Joblib serialization
│   ├── pipeline/
│   │   └── pipeline.py           # Orchestrates the full AutoML workflow
│   └── utils/
│       ├── dataset_config.py     # Pre-configured dataset definitions
│       ├── helper_functions.py   # Directory creation, DataFrame saving
│       ├── logger.py             # Logging utilities
│       ├── leaderboard.py        # Model leaderboard (CSV)
│       ├── visualization.py      # Plots: comparison, confusion matrix, feature importance
│       ├── eda_report.py         # EDA report generation
│       └── evaluation_report.py  # Evaluation summary generation
├── models/                       # Saved trained models (.joblib)
├── reports/                      # Leaderboard, evaluation summaries, plots
├── notebooks/                    # Jupyter notebooks for experimentation
├── main.py                       # CLI entry point (runs all configured datasets)
├── requirements.txt
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/DEEDARK9/end-to-end-automl-pipeline.git
cd end-to-end-automl-pipeline
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

### 4. Or run the CLI pipeline

Place your CSV files in `data/raw/`, configure them in `src/utils/dataset_config.py`, then:

```bash
python main.py
```

---

## 🖥️ Dashboard Pages

| # | Page | What It Does |
|---|------|-------------|
| 1 | **🏠 Home** | Project overview and visual AutoML workflow diagram |
| 2 | **📂 Dataset Upload** | Upload CSV → preview, stats, missing value chart, correlation heatmap |
| 3 | **🔬 Feature Analysis** | Detect feature types, view distributions, select target column |
| 4 | **⚙️ Pipeline Execution** | Run the full AutoML pipeline with live progress indicators |
| 5 | **🏅 Model Leaderboard** | Compare all trained models in a table and bar chart |
| 6 | **🏆 Best Model Results** | Best model metrics, feature importance, confusion matrix |
| 7 | **💾 Downloads** | Download cleaned CSV, processed CSV, and trained model (.joblib) |

---

## 🤖 Supported Models

### Classification
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

### Regression
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

---

## 📊 Evaluation Metrics

| Classification | Regression |
|---------------|-----------|
| Accuracy | MAE |
| Precision (weighted) | RMSE |
| Recall (weighted) | R² Score |
| F1 Score (weighted) | |

---

## 🔧 Using the Pipeline Programmatically

```python
from pathlib import Path
from src.pipeline.pipeline import run_pipeline

best_model, best_score, all_scores = run_pipeline(
    dataset_path=Path("data/raw/my_data.csv"),
    target_column="target",
    dataset_name="my_dataset",
)

print(f"Best model: {best_model} (Score: {best_score:.4f})")
```

---

## 📋 Pre-Configured Datasets

The project includes configurations for these datasets in `src/utils/dataset_config.py`:

| Dataset | Target Column | Problem Type |
|---------|--------------|-------------|
| Titanic | Survived | Classification |
| Iris | Species | Classification |
| Adult Income | income | Classification |
| Credit Fraud | Class | Classification |
| House Prices | price | Regression |
| Wine Quality | quality | Classification |

Place the CSV files in `data/raw/` to use them with `python main.py`.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** — Interactive dashboard
- **scikit-learn** — ML models, preprocessing, metrics
- **XGBoost** — Gradient boosting
- **pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn** — Visualizations
- **joblib** — Model serialization

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ by <a href="https://github.com/DEEDARK9">DEEDARK9</a>
</p>
