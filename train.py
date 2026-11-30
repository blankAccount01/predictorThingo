"""Train a CatBoost category partial-pooling model on train.csv.

No NNLS blend. The final prediction is:
    0.75 * global CatBoost + 0.25 * category-specific CatBoost
for projects in one of the supported categories.

The global model and category experts are saved for predict.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent
TARGET = "hours_spent"
DROP_COLUMNS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
CATEGORIES = ["app", "game", "tool", "website"]
CATEGORY_BLEND_WEIGHT = 0.25
CATEGORY_MIN_ROWS = 200
SEED = 42
ITERATIONS = 850
DEPTH = 8
LEARNING_RATE = 0.035
L2_LEAF_REG = 6


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = frame.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    cats = X.select_dtypes(include=["object", "string", "str", "bool"]).columns.tolist()
    for col in cats:
        X[col] = X[col].astype("string").fillna("__MISSING__").astype(str)
    return X, cats


def make_model() -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=ITERATIONS,
        depth=DEPTH,
        learning_rate=LEARNING_RATE,
        l2_leaf_reg=L2_LEAF_REG,
        loss_function="RMSE",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def main() -> None:
    started = time.perf_counter()
    data = pd.read_csv(BASE_DIR / "train.csv")
    y = np.log1p(data[TARGET].to_numpy(dtype=float))
    X, cats = prepare_features(data)
    category = data["project_category"].fillna("__MISSING__").astype(str).to_numpy()

    print(f"Training rows: {len(X):,}")
    print(f"Features: {X.shape[1]} | categorical: {len(cats)}")

    global_model = make_model()
    global_started = time.perf_counter()
    global_model.fit(X, y, cat_features=cats)
    global_model.save_model(str(BASE_DIR / "catboost_global.cbm"))
    print(f"Saved catboost_global.cbm in {time.perf_counter() - global_started:.1f}s")

    trained_categories = []
    for cat in CATEGORIES:
        mask = category == cat
        if mask.sum() < CATEGORY_MIN_ROWS:
            print(f"Skipping {cat}: only {mask.sum()} rows")
            continue
        expert_started = time.perf_counter()
        expert = make_model()
        expert.fit(
            X.loc[mask].reset_index(drop=True),
            y[mask],
            cat_features=cats,
        )
        path = BASE_DIR / f"catboost_category_{cat}.cbm"
        expert.save_model(str(path))
        trained_categories.append(cat)
        print(
            f"Saved {path} with {mask.sum():,} rows "
            f"in {time.perf_counter() - expert_started:.1f}s"
        )

    metadata = {
        "target": TARGET,
        "target_transform": "log1p",
        "category_blend_weight": CATEGORY_BLEND_WEIGHT,
        "categories": trained_categories,
        "cat_features": cats,
        "global_model": "catboost_global.cbm",
    }
    with open(BASE_DIR / "category_model_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Saved category_model_metadata.json")
    print(f"Total training time: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
