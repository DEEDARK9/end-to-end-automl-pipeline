from __future__ import annotations

from typing import Dict


DATASETS: Dict[str, dict] = {
    "titanic": {
        "dataset_name": "titanic",
        "file_name": "Titanic-Dataset.csv",
        "target_column": "Survived",
    },
    "iris": {
        "dataset_name": "iris",
        "file_name": "iris.csv",
        "target_column": "Species",
    },
    "adult_income": {
        "dataset_name": "adult_income",
        "file_name": "adult_income.csv",
        "target_column": "income",
    },
    "credit_fraud": {
        "dataset_name": "credit_fraud",
        "file_name": "credit_fraud.csv",
        "target_column": "Class",
    },
    "house_prices": {
        "dataset_name": "house_prices",
        "file_name": "house_prices.csv",
        "target_column": "price",
    },
    "wine_quality": {
        "dataset_name": "wine_quality",
        "file_name": "wine_quality.csv",
        "target_column": "quality",
    },
}
