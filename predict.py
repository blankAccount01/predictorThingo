from __future__ import annotations

import json
import os
import sys
from pathlib import Path

#Fix for MacOS
def _ensure_libomp() -> None:
    if sys.platform != "darwin" or os.environ.get("DYLD_LIBRARY_PATH"):
        return
    import importlib.util

    candidates = []
    for module in ("torch", "sklearn"):
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            continue
        base = Path(spec.origin).parent
        for rel in ("lib/libomp.dylib", ".dylibs/libomp.dylib"):
            candidate = base / rel
            if candidate.exists():
                candidates.append(candidate)
    if candidates:
        env = os.environ.copy()
        existing = env.get("DYLD_LIBRARY_PATH", "")
        env["DYLD_LIBRARY_PATH"] = str(candidates[0].parent) + (":" + existing if existing else "")
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)


_ensure_libomp()

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

ARTIFACT_DIR = Path("model_artifacts")
DROP_COLUMNS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]


def main() -> None:
    if not (ARTIFACT_DIR / "metadata.json").exists():
        raise FileNotFoundError("Run train.py first to create model_artifacts/")
    if not Path("test.csv").exists():
        raise FileNotFoundError("test.csv not found")

    with open(ARTIFACT_DIR / "metadata.json") as handle:
        metadata = json.load(handle)

    test_data = pd.read_csv("test.csv")
    project_ids = test_data["project_id"].copy()
    feature_columns = metadata["feature_columns"]
    cats = metadata["cat_features"]

    input_test = test_data.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    input_test = input_test.reindex(columns=feature_columns)

    # Normalize categorical values and map unseen values to the training sentinel.
    for col in cats:
        levels = metadata["category_levels"][col]
        values = input_test[col].astype("string").fillna("__MISSING__").astype(str)
        values = values.where(values.isin(levels), "__MISSING__")
        input_test[col] = values

    input_native = input_test.copy()
    for col in cats:
        input_native[col] = pd.Categorical(
            input_native[col], categories=metadata["category_levels"][col]
        )

    # XGBoost only accepts categories observed during training. Map unseen
    # values to a known observed category for the tree encoder.
    input_xgb = input_test.copy()
    for col in cats:
        levels = metadata["xgboost_levels"][col]
        fallback = "__MISSING__" if "__MISSING__" in levels else levels[0]
        values = input_xgb[col].astype("string").fillna(fallback).astype(str)
        values = values.where(values.isin(levels), fallback)
        input_xgb[col] = pd.Categorical(values, categories=levels)

    predictions = {}

    cb = CatBoostRegressor()
    cb.load_model(str(ARTIFACT_DIR / "catboost_global.cbm"))
    predictions["catboost"] = np.maximum(cb.predict(input_test), 0)

    lgb = joblib.load(ARTIFACT_DIR / "lightgbm.joblib")
    predictions["lightgbm"] = np.maximum(lgb.predict(input_native), 0)

    xgb = XGBRegressor()
    xgb.load_model(str(ARTIFACT_DIR / "xgboost.json"))
    predictions["xgboost"] = np.maximum(xgb.predict(input_xgb), 0)

    preprocessor = joblib.load(ARTIFACT_DIR / "extratrees_preprocessor.joblib")
    et = joblib.load(ARTIFACT_DIR / "extratrees.joblib")
    predictions["extratrees"] = np.maximum(
        et.predict(preprocessor.transform(input_test)), 0
    )

    # Category partial pooling: start with CatBoost global and shrink toward
    # category experts for rows in expert categories.
    category_blend = predictions["catboost"].copy()
    category_values = input_test["project_category"].astype(str).to_numpy()
    blend_weight = float(metadata["category_blend_weight"])
    for cat in metadata["category_experts"]:
        mask = category_values == cat
        if not mask.any():
            continue
        expert = CatBoostRegressor()
        expert.load_model(str(ARTIFACT_DIR / f"catboost_category_{cat}.cbm"))
        expert_pred = np.maximum(expert.predict(input_test.loc[mask]), 0)
        category_blend[mask] = (
            (1 - blend_weight) * category_blend[mask] + blend_weight * expert_pred
        )
    predictions["category_blend"] = np.maximum(category_blend, 0)

    blend_log = np.zeros(len(input_test), dtype=float)
    for name, weight in metadata["blend_weights"].items():
        if name not in predictions:
            raise KeyError(f"Missing prediction component: {name}")
        blend_log += float(weight) * predictions[name]

    hours = np.maximum(np.expm1(np.maximum(blend_log, 0)), 0)
    output = pd.DataFrame({"project_id": project_ids, "hours_spent": hours})
    output.to_csv("predictions.csv", index=False)

    print("Predictions generated:", len(output))
    print("\nPrediction statistics:")
    print(output["hours_spent"].describe())


if __name__ == "__main__":
    main()
