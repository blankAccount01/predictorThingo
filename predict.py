"""Generate predictions for test.csv using category partial pooling."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent
DROP_COLUMNS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]


def main() -> None: 
    if not (BASE_DIR / "test.csv").exists():
        raise FileNotFoundError(f"test.csv not found in {BASE_DIR}")
    if not (BASE_DIR / "category_model_metadata.json").exists():
        raise FileNotFoundError("Run train.py first")

    with open(BASE_DIR / "category_model_metadata.json") as handle:
        metadata = json.load(handle)

    test_data = pd.read_csv(BASE_DIR / "test.csv")
    project_ids = test_data["project_id"].copy()

    global_model = CatBoostRegressor()
    global_model.load_model(str(BASE_DIR / metadata["global_model"]))
    feature_columns = global_model.feature_names_
    cat_indices = list(global_model.get_cat_feature_indices())
    cat_features = [feature_columns[i] for i in cat_indices]

    input_test = test_data.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    input_test = input_test.reindex(columns=feature_columns)

    for col in cat_features:
        input_test[col] = (
            input_test[col].astype("string").fillna("__MISSING__").astype(str)
        )

    global_prediction = np.maximum(global_model.predict(input_test), 0)
    blended_prediction = global_prediction.copy()
    category_values = input_test["project_category"].astype(str).to_numpy()
    weight = float(metadata["category_blend_weight"])

    for category in metadata["categories"]:
        mask = category_values == category
        if not mask.any():
            continue
        expert = CatBoostRegressor()
        expert.load_model(str(BASE_DIR / f"catboost_category_{category}.cbm"))
        expert_prediction = np.maximum(expert.predict(input_test.loc[mask]), 0)
        blended_prediction[mask] = (
            (1 - weight) * blended_prediction[mask]
            + weight * expert_prediction
        )

    hours = np.maximum(np.expm1(np.maximum(blended_prediction, 0)), 0)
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
