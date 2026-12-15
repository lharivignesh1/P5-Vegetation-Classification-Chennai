"""
Method 2: Supervised Random Forest Vegetation Classification for Project P5.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

from ndvi_classification import NODATA_UINT8, export_classification_raster

LOGGER = logging.getLogger(__name__)

PREDICTOR_COLUMNS = [
    "B2",
    "B3",
    "B4",
    "B8",
    "B11",
    "B12",
    "NDVI",
    "SAVI",
    "EVI",
    "NDWI",
    "NDBI",
]


def train_random_forest(
    dev_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    models_dir: Path | None = None,
    stats_dir: Path | None = None,
    tune_on_dev: bool = True,
) -> tuple[RandomForestClassifier, pd.DataFrame]:
    """
    Train Random Forest classifier using the 11 predictors on the development dataset.
    Optionally performs spatial-block CV tuning strictly within the development set.
    """
    if feature_cols is None:
        feature_cols = PREDICTOR_COLUMNS

    X_train = dev_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = dev_df["class_id"].to_numpy(dtype=int)

    # Spatial block CV inside development set (fallback to StratifiedKFold if block_id missing)
    has_blocks = "block_id" in dev_df.columns and dev_df["block_id"].nunique() >= 5
    if has_blocks:
        cv = GroupKFold(n_splits=5)
        groups = dev_df["block_id"].to_numpy()
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        groups = None

    candidate_configs = [
        {"name": "RF_Baseline_100", "n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
    ]
    if tune_on_dev:
        candidate_configs.extend(
            [
                {"name": "RF_200_depthNone", "n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
                {"name": "RF_200_depth15_leaf2", "n_estimators": 200, "max_depth": 15, "min_samples_leaf": 2, "max_features": "sqrt"},
                {"name": "RF_300_depth20_leaf2", "n_estimators": 300, "max_depth": 20, "min_samples_leaf": 2, "max_features": "sqrt"},
            ]
        )

    cv_rows: list[dict[str, Any]] = []
    for cfg in candidate_configs:
        clf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            random_state=42,
            n_jobs=-1,
        )
        scores = cross_val_score(clf, X_train, y_train, cv=cv, groups=groups, scoring="f1", n_jobs=-1)
        bal_scores = cross_val_score(
            clf, X_train, y_train, cv=cv, groups=groups, scoring="balanced_accuracy", n_jobs=-1
        )
        cv_rows.append(
            {
                "config": cfg["name"],
                "n_estimators": cfg["n_estimators"],
                "max_depth": str(cfg["max_depth"]),
                "min_samples_leaf": cfg["min_samples_leaf"],
                "cv_f1_mean": float(np.mean(scores)),
                "cv_f1_std": float(np.std(scores)),
                "cv_balanced_acc_mean": float(np.mean(bal_scores)),
            }
        )

    cv_df = pd.DataFrame(cv_rows)
    if stats_dir is not None:
        stats_dir.mkdir(parents=True, exist_ok=True)
        cv_df.to_csv(stats_dir / "rf_dev_cv_tuning.csv", index=False)

    # Prefer baseline unless a tuned config improves CV F1 by > 0.002
    baseline_f1 = cv_df.iloc[0]["cv_f1_mean"]
    best_idx = int(cv_df["cv_f1_mean"].idxmax())
    if best_idx > 0 and (cv_df.loc[best_idx, "cv_f1_mean"] - baseline_f1) > 0.002:
        chosen_cfg = candidate_configs[best_idx]
    else:
        chosen_cfg = candidate_configs[0]

    rf_model = RandomForestClassifier(
        n_estimators=chosen_cfg["n_estimators"],
        max_depth=chosen_cfg["max_depth"],
        min_samples_leaf=chosen_cfg["min_samples_leaf"],
        max_features=chosen_cfg["max_features"],
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    LOGGER.info(
        "Trained Random Forest (%s) on %d dev samples | OOB accuracy=%.4f",
        chosen_cfg["name"],
        len(dev_df),
        float(rf_model.oob_score_),
    )

    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "random_forest_vegetation.joblib"
        joblib.dump(rf_model, model_path)
        LOGGER.info("Saved Random Forest model to %s", model_path)

    return rf_model, cv_df


def compute_feature_importance(
    rf_model: RandomForestClassifier,
    test_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    stats_dir: Path | None = None,
) -> pd.DataFrame:
    """Calculate Mean Decrease in Impurity (MDI) and Permutation Feature Importance (PFI)."""
    if feature_cols is None:
        feature_cols = PREDICTOR_COLUMNS

    mdi = rf_model.feature_importances_
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["class_id"].to_numpy(dtype=int)

    pfi = permutation_importance(
        rf_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=42,
        scoring="balanced_accuracy",
        n_jobs=-1,
    )

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "mdi_importance": mdi.astype(float),
            "pfi_importance_mean": pfi.importances_mean.astype(float),
            "pfi_importance_std": pfi.importances_std.astype(float),
        }
    ).sort_values(by="mdi_importance", ascending=False).reset_index(drop=True)
    imp_df["mdi_rank"] = np.arange(1, len(imp_df) + 1)
    pfi_order = imp_df["pfi_importance_mean"].rank(ascending=False, method="min").astype(int)
    imp_df["pfi_rank"] = pfi_order

    if stats_dir is not None:
        stats_dir.mkdir(parents=True, exist_ok=True)
        imp_df.to_csv(stats_dir / "feature_importance.csv", index=False)

    LOGGER.info("Top MDI features: %s", ", ".join(imp_df["feature"].head(5).tolist()))
    return imp_df


def predict_raster_random_forest(
    rf_model: RandomForestClassifier,
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    base_profile: dict[str, Any],
    out_path: Path,
    feature_cols: list[str] | None = None,
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Apply trained Random Forest model to all valid raster pixels in memory-safe batches."""
    if feature_cols is None:
        feature_cols = PREDICTOR_COLUMNS

    all_layers = {**bands, **indices}
    height, width = valid_mask.shape

    layer_valid_mask = valid_mask.copy()
    for col in feature_cols:
        layer_valid_mask &= np.isfinite(all_layers[col])

    valid_indices = np.flatnonzero(layer_valid_mask)
    n_valid = valid_indices.size
    if n_valid == 0:
        raise ValueError("No valid pixels available for Random Forest spatial prediction.")

    X_valid = np.empty((n_valid, len(feature_cols)), dtype=np.float32)
    for j, col in enumerate(feature_cols):
        X_valid[:, j] = all_layers[col].ravel()[valid_indices]

    preds_valid = np.empty(n_valid, dtype=np.uint8)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        preds_valid[start:end] = rf_model.predict(X_valid[start:end]).astype(np.uint8)

    out_flat = np.full(height * width, NODATA_UINT8, dtype=np.uint8)
    out_flat[valid_indices] = preds_valid
    classified = out_flat.reshape((height, width))

    export_classification_raster(classified, base_profile, out_path, description="RF_Vegetation_Classification")
    return classified
