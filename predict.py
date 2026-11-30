"""Generate predictions with the global CatBoost seed-bagged model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent
SEEDS = [23, 42, 100]
DROP_COLUMNS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]


def main() -> None:
    test_path = BASE_DIR / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"test.csv not found in {BASE_DIR}")

    test_data = pd.read_csv(test_path)
    project_ids = test_data["project_id"].copy()

    models = []
    for seed in SEEDS:
        path = BASE_DIR / f"catboost_seed_{seed}.cbm"
        if not path.exists():
            raise FileNotFoundError(f"Missing model {path}. Run train.py first.")
        model = CatBoostRegressor()
        model.load_model(str(path))
        models.append(model)

    feature_columns = models[0].feature_names_
    cat_indices = list(models[0].get_cat_feature_indices())
    cat_features = [feature_columns[i] for i in cat_indices]

    input_test = test_data.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    input_test = input_test.reindex(columns=feature_columns)
    for col in cat_features:
        input_test[col] = (
            input_test[col].astype("string").fillna("__MISSING__").astype(str)
        )

    all_predictions = [model.predict(input_test) for model in models]
    predictions = np.mean(all_predictions, axis=0)
    hours = np.maximum(np.expm1(np.maximum(predictions, 0)), 0)

    output = pd.DataFrame({
        "project_id": project_ids,
        "hours_spent": hours,
    })
    output.to_csv(BASE_DIR / "predictions.csv", index=False)

    print("Predictions generated:", len(output))
    print("\nPrediction statistics:")
    print(output["hours_spent"].describe())


if __name__ == "__main__":
    main()
