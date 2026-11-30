"""Train the final blended model on train.csv.

Components:
  - CatBoost global model
  - Optimised LightGBM
  - XGBoost
  - ExtraTrees
  - Category partial-pooling CatBoost blend (global + category experts)

Blend weights are learned from out-of-fold predictions with non-negative least
squares. Prediction is done by predict.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# XGBoost/LightGBM on macOS need libomp. Re-exec with the libomp bundled in
# torch/sklearn before importing either library.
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
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

TARGET = "hours_spent"
DROP_COLUMNS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
ARTIFACT_DIR = Path("model_artifacts")
SEED = 42
CATEGORY_BLEND_WEIGHT = 0.25


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = frame.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    cats = X.select_dtypes(include=["object", "string", "str", "bool"]).columns.tolist()
    for col in cats:
        X[col] = X[col].astype("string").fillna("__MISSING__").astype(str)
    return X, cats


def dense_preprocessor(num_cols: list[str], cats: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
        ), num_cols),
        ("cat", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__MISSING__"),
            OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False),
        ), cats),
    ])


def cb_model():
    return CatBoostRegressor(
        loss_function="RMSE", iterations=850, depth=8, learning_rate=.035,
        l2_leaf_reg=6, random_seed=SEED, verbose=False,
        allow_writing_files=False, thread_count=-1,
    )


def lgb_model():
    return LGBMRegressor(
        objective="regression", metric="rmse", n_estimators=700,
        learning_rate=.015, num_leaves=31, min_child_samples=5,
        feature_fraction=.8, bagging_fraction=.6, bagging_freq=1,
        lambda_l1=0.0, lambda_l2=5.0, cat_smooth=20.0,
        min_data_per_group=5, max_cat_threshold=16, max_depth=10,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )


def xgb_model():
    return XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse",
        n_estimators=800, learning_rate=.03, max_depth=4,
        subsample=.8, colsample_bytree=.8, min_child_weight=3,
        reg_lambda=5.0, tree_method="hist", enable_categorical=True,
        max_cat_to_onehot=1, n_jobs=-1, random_state=SEED, verbosity=0,
    )


def rmsle_log(y_log: np.ndarray, pred_log: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_log - np.maximum(pred_log, 0)) ** 2)))


def main() -> None:
    started = time.perf_counter()
    ARTIFACT_DIR.mkdir(exist_ok=True)
    data = pd.read_csv("train.csv")
    X, cats = prepare_features(data)
    num_cols = [c for c in X.columns if c not in cats]
    y = np.log1p(data[TARGET].to_numpy(dtype=float))
    category = data["project_category"].fillna("__MISSING__").astype(str).to_numpy()
    X_native = X.copy()
    for col in cats:
        X_native[col] = X_native[col].astype("category")
    category_levels = {
        col: sorted(set(X[col].unique().tolist()) | {"__MISSING__"}) for col in cats
    }
    # XGBoost native categorical encoding records only categories observed during
    # training. Keep that exact mapping for inference and use a known fallback
    # for unseen categories.
    xgboost_levels = {
        col: sorted(X[col].unique().tolist()) for col in cats
    }
    X_xgb = X.copy()
    for col in cats:
        X_xgb[col] = pd.Categorical(X_xgb[col], categories=xgboost_levels[col])

    # OOF predictions for blend-weight selection.
    names = ["catboost", "lightgbm", "xgboost", "extratrees", "category_blend"]
    oof = {name: np.zeros(len(y)) for name in names}
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X))
    for fold, (train_idx, valid_idx) in enumerate(folds, start=1):
        fold_started = time.perf_counter()
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_valid = X.iloc[valid_idx].reset_index(drop=True)
        Xn_train = X_native.iloc[train_idx].reset_index(drop=True)
        Xn_valid = X_native.iloc[valid_idx].reset_index(drop=True)
        Xx_train = X_xgb.iloc[train_idx].reset_index(drop=True)
        Xx_valid = X_xgb.iloc[valid_idx].reset_index(drop=True)
        y_train = y[train_idx]

        global_model = cb_model()
        global_model.fit(X_train, y_train, cat_features=cats)
        oof["catboost"][valid_idx] = np.maximum(global_model.predict(X_valid), 0)

        lgb = lgb_model()
        lgb.fit(Xn_train, y_train, categorical_feature=cats)
        oof["lightgbm"][valid_idx] = np.maximum(lgb.predict(Xn_valid), 0)

        xgb = xgb_model()
        xgb.fit(Xx_train, y_train)
        oof["xgboost"][valid_idx] = np.maximum(xgb.predict(Xx_valid), 0)

        prep = dense_preprocessor(num_cols, cats)
        Z_train = prep.fit_transform(X_train)
        Z_valid = prep.transform(X_valid)
        et = ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=.8,
            n_jobs=-1, random_state=SEED,
        )
        et.fit(Z_train, y_train)
        oof["extratrees"][valid_idx] = np.maximum(et.predict(Z_valid), 0)

        # Category partial pooling for the OOF blend.
        blend = oof["catboost"][valid_idx].copy()
        cat_train = category[train_idx]
        cat_valid = category[valid_idx]
        for cat in ["app", "game", "tool", "website"]:
            mask_train = cat_train == cat
            mask_valid = cat_valid == cat
            if mask_train.sum() >= 200 and mask_valid.any():
                expert = cb_model()
                expert.fit(
                    X_train[mask_train].reset_index(drop=True),
                    y_train[mask_train],
                    cat_features=cats,
                )
                blend[mask_valid] = (
                    (1 - CATEGORY_BLEND_WEIGHT) * blend[mask_valid]
                    + CATEGORY_BLEND_WEIGHT * np.maximum(expert.predict(X_valid[mask_valid]), 0)
                )
        oof["category_blend"][valid_idx] = np.maximum(blend, 0)
        print(f"Fold {fold}/5 complete in {time.perf_counter() - fold_started:.1f}s")

    print("\nOOF component scores:")
    for name in names:
        print(f"  {name:16s} {rmsle_log(y, oof[name]):.5f}")

    OOF_matrix = np.column_stack([oof[name] for name in names])
    weights, _ = nnls(OOF_matrix, y)
    blend_oof = np.maximum(OOF_matrix @ weights, 0)
    print(f"  NNLS blend       {rmsle_log(y, blend_oof):.5f}")
    print("\nNNLS weights:")
    for name, weight in zip(names, weights):
        print(f"  {name:16s} {weight:.6f}")

    # Refit every component on all training rows for prediction.
    print("\nTraining final components on all rows...")
    global_model = cb_model()
    global_model.fit(X, y, cat_features=cats)
    global_model.save_model(str(ARTIFACT_DIR / "catboost_global.cbm"))

    experts = []
    for cat in ["app", "game", "tool", "website"]:
        mask = category == cat
        if mask.sum() >= 200:
            expert = cb_model()
            expert.fit(X.loc[mask].reset_index(drop=True), y[mask], cat_features=cats)
            expert.save_model(str(ARTIFACT_DIR / f"catboost_category_{cat}.cbm"))
            experts.append(cat)

    lgb = lgb_model()
    lgb.fit(X_native, y, categorical_feature=cats)
    joblib.dump(lgb, ARTIFACT_DIR / "lightgbm.joblib")

    xgb = xgb_model()
    xgb.fit(X_xgb, y)
    xgb.save_model(str(ARTIFACT_DIR / "xgboost.json"))

    prep = dense_preprocessor(num_cols, cats)
    Z = prep.fit_transform(X)
    et = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=.8,
        n_jobs=-1, random_state=SEED,
    )
    et.fit(Z, y)
    joblib.dump(prep, ARTIFACT_DIR / "extratrees_preprocessor.joblib")
    joblib.dump(et, ARTIFACT_DIR / "extratrees.joblib")

    metadata = {
        "target": TARGET,
        "target_transform": "log1p",
        "feature_columns": list(X.columns),
        "cat_features": cats,
        "category_levels": category_levels,
        "xgboost_levels": xgboost_levels,
        "category_experts": experts,
        "category_blend_weight": CATEGORY_BLEND_WEIGHT,
        "blend_components": names,
        "blend_weights": {name: float(weight) for name, weight in zip(names, weights)},
        "artifact_dir": str(ARTIFACT_DIR),
        "oof_scores": {name: rmsle_log(y, oof[name]) for name in names},
        "oof_blend_score": rmsle_log(y, blend_oof),
    }
    with open(ARTIFACT_DIR / "metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"\nSaved artifacts in {ARTIFACT_DIR.resolve()}")
    print(f"Total training time: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
