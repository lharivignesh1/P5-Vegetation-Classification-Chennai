"""
Method 1: NDVI Threshold-Based Vegetation Classification for Project P5.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import skew
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

LOGGER = logging.getLogger(__name__)

CANDIDATE_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
NODATA_UINT8 = 255


def analyze_ndvi_distribution(ndvi_arr: np.ndarray, stats_dir: Path) -> dict[str, float]:
    """Compute descriptive statistics of valid NDVI pixels and save to CSV."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    vals = ndvi_arr[np.isfinite(ndvi_arr)]
    if vals.size == 0:
        raise ValueError("NDVI array contains no finite valid pixels.")

    stats = {
        "valid_pixels": int(vals.size),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "skewness": float(skew(vals)),
        "p05": float(np.percentile(vals, 5)),
        "p25": float(np.percentile(vals, 25)),
        "p75": float(np.percentile(vals, 75)),
        "p95": float(np.percentile(vals, 95)),
    }
    pd.DataFrame([stats]).to_csv(stats_dir / "ndvi_distribution_stats.csv", index=False)
    LOGGER.info(
        "NDVI stats | min=%.4f max=%.4f mean=%.4f median=%.4f std=%.4f",
        stats["min"],
        stats["max"],
        stats["mean"],
        stats["median"],
        stats["std"],
    )
    return stats


def evaluate_candidate_thresholds(
    dev_df: pd.DataFrame,
    stats_dir: Path,
    thresholds: list[float] | None = None,
    selection_metric: str = "f1",
) -> tuple[float, pd.DataFrame]:
    """
    Evaluate candidate NDVI thresholds strictly on the development reference samples
    and select the optimal threshold using F1-score or balanced accuracy.
    """
    stats_dir.mkdir(parents=True, exist_ok=True)
    if thresholds is None:
        thresholds = CANDIDATE_THRESHOLDS

    y_true = dev_df["class_id"].to_numpy(dtype=int)
    ndvi_vals = dev_df["NDVI"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        y_pred = (ndvi_vals > thr).astype(int)
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "overall_accuracy": float(accuracy_score(y_true, y_pred)),
                "vegetation_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "vegetation_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "vegetation_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            }
        )

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(stats_dir / "ndvi_threshold_sensitivity.csv", index=False)

    metric_col = "vegetation_f1" if selection_metric.lower() == "f1" else "balanced_accuracy"
    best_row = sens_df.sort_values(
        by=[metric_col, "balanced_accuracy", "overall_accuracy"],
        ascending=False,
    ).iloc[0]
    selected_threshold = float(best_row["threshold"])

    selected_df = pd.DataFrame(
        [
            {
                "selected_threshold": selected_threshold,
                "selection_criterion": metric_col,
                "dev_samples_count": int(len(dev_df)),
                "dev_overall_accuracy": float(best_row["overall_accuracy"]),
                "dev_vegetation_precision": float(best_row["vegetation_precision"]),
                "dev_vegetation_recall": float(best_row["vegetation_recall"]),
                "dev_vegetation_f1": float(best_row["vegetation_f1"]),
                "dev_balanced_accuracy": float(best_row["balanced_accuracy"]),
            }
        ]
    )
    selected_df.to_csv(stats_dir / "selected_ndvi_threshold.csv", index=False)
    LOGGER.info(
        "Selected NDVI threshold = %.2f (dev %s=%.4f, balanced_acc=%.4f)",
        selected_threshold,
        metric_col,
        float(best_row[metric_col]),
        float(best_row["balanced_accuracy"]),
    )
    return selected_threshold, sens_df


def classify_ndvi_array(
    ndvi_arr: np.ndarray,
    threshold: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Classify NDVI raster into Class 1 (Vegetation: NDVI > threshold),
    Class 0 (Non-Vegetation: NDVI <= threshold), and 255 (NoData).
    """
    finite_mask = np.isfinite(ndvi_arr)
    if valid_mask is not None:
        finite_mask = finite_mask & valid_mask

    classified = np.where(
        finite_mask,
        np.where(ndvi_arr > threshold, 1, 0),
        NODATA_UINT8,
    ).astype(np.uint8)
    return classified


def export_classification_raster(
    classified: np.ndarray,
    base_profile: dict[str, Any],
    out_path: Path,
    description: str = "Vegetation_Classification",
) -> Path:
    """Write uint8 classification raster (1=Vegetation, 0=Non-Vegetation, 255=NoData)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = base_profile.copy()
    profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=NODATA_UINT8,
        compress="deflate",
        tiled=True,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(classified.astype(np.uint8), 1)
        dst.set_band_description(1, description)
    LOGGER.info("Exported classification raster: %s", out_path)
    return out_path
