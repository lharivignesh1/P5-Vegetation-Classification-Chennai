"""Unit tests for NDVI thresholding, Random Forest training/prediction, accuracy, and area logic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from accuracy_evaluation import compute_method_metrics
from area_statistics import compute_area_statistics
from ndvi_classification import NODATA_UINT8, classify_ndvi_array, evaluate_candidate_thresholds
from preprocessing import MissingInputError, validate_inputs
from random_forest import PREDICTOR_COLUMNS, predict_raster_random_forest, train_random_forest


def test_ndvi_threshold_logic_and_nodata() -> None:
    ndvi = np.array([[0.10, 0.25, 0.26, np.nan]], dtype=np.float32)
    valid_mask = np.array([[True, True, True, False]], dtype=bool)
    cls = classify_ndvi_array(ndvi, threshold=0.25, valid_mask=valid_mask)

    assert cls.dtype == np.uint8
    assert list(cls[0]) == [0, 0, 1, NODATA_UINT8]


def test_threshold_selection_on_dev_samples(tmp_path: Path) -> None:
    dev_df = pd.DataFrame(
        {
            "NDVI": [0.05, 0.12, 0.18, 0.28, 0.45, 0.62],
            "class_id": [0, 0, 0, 1, 1, 1],
        }
    )
    selected_thr, sens_df = evaluate_candidate_thresholds(dev_df, stats_dir=tmp_path, selection_metric="f1")
    assert selected_thr in [0.20, 0.25]
    assert (tmp_path / "ndvi_threshold_sensitivity.csv").exists()
    assert (tmp_path / "selected_ndvi_threshold.csv").exists()
    assert sens_df["vegetation_f1"].max() == 1.0


def test_random_forest_training_and_prediction(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 120
    # Synthetic separable spectral predictors for unit testing classifier wiring
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    data: dict[str, np.ndarray] = {}
    for col in PREDICTOR_COLUMNS:
        shift = 0.35 if col in ("B8", "NDVI", "SAVI", "EVI") else -0.10
        data[col] = rng.normal(loc=0.2 + y * shift, scale=0.05, size=n).astype(np.float32)
    data["class_id"] = y
    data["block_id"] = np.arange(n) % 6
    dev_df = pd.DataFrame(data)

    model, cv_df = train_random_forest(dev_df, models_dir=tmp_path, stats_dir=tmp_path, tune_on_dev=False)
    assert (tmp_path / "random_forest_vegetation.joblib").exists()
    assert not cv_df.empty

    # Predict tiny 4x4 raster with 1 invalid pixel
    valid_mask = np.ones((4, 4), dtype=bool)
    valid_mask[0, 0] = False
    bands = {c: np.where(valid_mask, 0.2, np.nan).astype(np.float32) for c in PREDICTOR_COLUMNS[:6]}
    indices = {c: np.where(valid_mask, 0.5, np.nan).astype(np.float32) for c in PREDICTOR_COLUMNS[6:]}
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32644",
        "transform": from_origin(400000.0, 1450000.0, 10.0, 10.0),
    }
    out_tif = tmp_path / "rf_test.tif"
    pred_arr = predict_raster_random_forest(model, bands, indices, valid_mask, profile, out_tif)
    assert pred_arr.shape == (4, 4)
    assert pred_arr[0, 0] == NODATA_UINT8
    assert set(np.unique(pred_arr[valid_mask])).issubset({0, 1})


def test_accuracy_metrics_and_area_calculations(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    m = compute_method_metrics(y_true, y_pred, "TestMethod")
    assert np.isclose(m["overall_accuracy"], 0.75)
    assert np.isclose(m["vegetation_precision"], 0.75)
    assert np.isclose(m["vegetation_recall"], 0.75)
    assert np.isclose(m["cohens_kappa"], 0.50)

    ndvi_cls = np.array([[1, 0], [1, NODATA_UINT8]], dtype=np.uint8)
    rf_cls = np.array([[1, 1], [0, NODATA_UINT8]], dtype=np.uint8)
    transform = from_origin(400000.0, 1450000.0, 10.0, 10.0)
    area_df, agree_df = compute_area_statistics(ndvi_cls, rf_cls, transform, tmp_path)

    # 3 valid pixels * 100 m2 = 300 m2
    ndvi_veg = area_df[(area_df["method"] == "NDVI Thresholding") & (area_df["class_id"] == 1)].iloc[0]
    assert np.isclose(ndvi_veg["area_m2"], 200.0)
    assert np.isclose(ndvi_veg["area_ha"], 0.02)
    assert np.isclose(ndvi_veg["area_km2"], 0.0002)
    assert np.isclose(agree_df["area_m2"].sum(), 300.0)


def test_missing_input_error(tmp_path: Path) -> None:
    with pytest.raises(MissingInputError, match="Missing Sentinel-2 GeoTIFF"):
        validate_inputs(tmp_path / "missing_s2.tif", tmp_path / "missing_b.geojson")
