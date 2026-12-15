"""
Reference-Based Agreement Assessment and Comparative Method Evaluation for Project P5.

Evaluates NDVI Thresholding and Random Forest against spatially held-out
ESA WorldCover-derived reference samples (2021 historical reference; NOT
field-verified ground-truth accuracy).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LOGGER = logging.getLogger(__name__)


def verify_spatial_separation(dev_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Verify geographic separation between development and testing reference samples."""
    dev_blocks = set(dev_df["block_id"].astype(int).tolist())
    test_blocks = set(test_df["block_id"].astype(int).tolist())
    overlap_blocks = dev_blocks.intersection(test_blocks)
    if overlap_blocks:
        raise ValueError(f"Spatial leakage detected: {len(overlap_blocks)} overlapping blocks between dev and test.")

    min_spacing_m = float("nan")
    if {"x_utm", "y_utm"}.issubset(dev_df.columns) and {"x_utm", "y_utm"}.issubset(test_df.columns):
        dists = cdist(dev_df[["x_utm", "y_utm"]].to_numpy(), test_df[["x_utm", "y_utm"]].to_numpy())
        min_spacing_m = float(np.min(dists))

    return {
        "dev_samples": int(len(dev_df)),
        "test_samples": int(len(test_df)),
        "dev_veg": int((dev_df["class_id"] == 1).sum()),
        "dev_nonveg": int((dev_df["class_id"] == 0).sum()),
        "test_veg": int((test_df["class_id"] == 1).sum()),
        "test_nonveg": int((test_df["class_id"] == 0).sum()),
        "dev_blocks": int(len(dev_blocks)),
        "test_blocks": int(len(test_blocks)),
        "overlapping_blocks": int(len(overlap_blocks)),
        "min_dev_test_spacing_m": round(min_spacing_m, 2),
    }


def compute_method_metrics(y_true: np.ndarray, y_pred: np.ndarray, method_name: str) -> dict[str, Any]:
    """
    Compute full accuracy/agreement metrics and confusion matrix entries
    (OA, Precision/User's Accuracy, Recall/Producer's Accuracy, F1, Balanced Acc, Kappa).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    oa = float(accuracy_score(y_true, y_pred))
    veg_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    veg_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    veg_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    nonveg_prec = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    nonveg_rec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    nonveg_f1 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "method": method_name,
        "test_samples": int(len(y_true)),
        "overall_accuracy": oa,
        "overall_accuracy_pct": oa * 100.0,
        "vegetation_precision": veg_prec,
        "vegetation_recall": veg_rec,
        "vegetation_f1": veg_f1,
        "vegetation_producers_accuracy": veg_rec,
        "vegetation_users_accuracy": veg_prec,
        "vegetation_class_accuracy": veg_rec,
        "non_vegetation_precision": nonveg_prec,
        "non_vegetation_recall": nonveg_rec,
        "non_vegetation_f1": nonveg_f1,
        "non_vegetation_producers_accuracy": nonveg_rec,
        "non_vegetation_users_accuracy": nonveg_prec,
        "non_vegetation_class_accuracy": nonveg_rec,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "cohens_kappa": kappa,
        "tn_nonveg_correct": tn,
        "fp_nonveg_as_veg": fp,
        "fn_veg_as_nonveg": fn,
        "tp_veg_correct": tp,
    }


def evaluate_methods_on_test_set(
    test_df: pd.DataFrame,
    ndvi_threshold: float,
    rf_model: Any,
    feature_cols: list[str],
    stats_dir: Path,
    rf_ndvi_only_model: Any | None = None,
    dev_df: pd.DataFrame | None = None,
    reference_dataset: str = "ESA WorldCover 10m v200",
    reference_year: int = 2021,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Evaluate NDVI Thresholding and Random Forest on the exact same spatially held-out
    reference samples. Exports comparative metrics, confusion matrices, classification
    reports, and validation_summary.csv.
    """
    stats_dir.mkdir(parents=True, exist_ok=True)
    y_true = test_df["class_id"].to_numpy(dtype=int)

    spatial_info: dict[str, Any] = {}
    if dev_df is not None:
        spatial_info = verify_spatial_separation(dev_df, test_df)

    predictions: dict[str, np.ndarray] = {
        "NDVI Thresholding": (test_df["NDVI"].to_numpy(dtype=float) > ndvi_threshold).astype(int),
        "Random Forest (11 predictors)": rf_model.predict(test_df[feature_cols].to_numpy(dtype=np.float32)).astype(int),
    }
    if rf_ndvi_only_model is not None:
        predictions["Random Forest (NDVI only)"] = rf_ndvi_only_model.predict(
            test_df[["NDVI"]].to_numpy(dtype=np.float32)
        ).astype(int)

    summary_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    cms: dict[str, np.ndarray] = {}

    interpretation = (
        f"Agreement with spatially held-out {reference_dataset}-derived reference samples ({reference_year}); "
        "not field-verified ground-truth accuracy"
    )

    for method_name, y_pred in predictions.items():
        metrics = compute_method_metrics(y_true, y_pred, method_name)
        metrics["reference_dataset"] = reference_dataset
        metrics["reference_year"] = int(reference_year)
        metrics["metric_interpretation"] = interpretation
        summary_rows.append(metrics)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cms[method_name] = cm
        cm_rows.append(
            {
                "method": method_name,
                "actual_nonveg_pred_nonveg": int(cm[0, 0]),
                "actual_nonveg_pred_veg": int(cm[0, 1]),
                "actual_veg_pred_nonveg": int(cm[1, 0]),
                "actual_veg_pred_veg": int(cm[1, 1]),
            }
        )

        val_row = {**metrics, **spatial_info}
        validation_rows.append(val_row)

        rep_dict = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Non-Vegetation", "Vegetation"],
            output_dict=True,
            zero_division=0,
        )
        for label_name, vals in rep_dict.items():
            if isinstance(vals, dict):
                report_rows.append(
                    {
                        "method": method_name,
                        "label": label_name,
                        "precision": float(vals["precision"]),
                        "recall": float(vals["recall"]),
                        "f1_score": float(vals["f1-score"]),
                        "support": int(vals["support"]),
                    }
                )
            else:
                report_rows.append(
                    {
                        "method": method_name,
                        "label": label_name,
                        "precision": float(vals),
                        "recall": float(vals),
                        "f1_score": float(vals),
                        "support": int(len(y_true)),
                    }
                )

        LOGGER.info(
            "%s | Agreement OA=%.2f%% | Veg F1=%.4f | Balanced Acc=%.4f | Kappa=%.4f",
            method_name,
            metrics["overall_accuracy_pct"],
            metrics["vegetation_f1"],
            metrics["balanced_accuracy"],
            metrics["cohens_kappa"],
        )

    comp_df = pd.DataFrame(summary_rows)
    comp_df.to_csv(stats_dir / "comparative_accuracy.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(stats_dir / "confusion_matrices.csv", index=False)
    pd.DataFrame(report_rows).to_csv(stats_dir / "classification_reports.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(stats_dir / "validation_summary.csv", index=False)

    return comp_df, cms
