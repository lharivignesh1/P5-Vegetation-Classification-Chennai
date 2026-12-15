"""Scientific audit and consistency tests for Project P5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from accuracy_evaluation import compute_method_metrics, verify_spatial_separation
from preprocessing import verify_raster_alignment


def _load_cfg() -> dict:
    with (PROJECT_ROOT / "config" / "project_config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_date_configuration_consistency() -> None:
    cfg = _load_cfg()
    gee_txt = (PROJECT_ROOT / "gee" / "satellite_data_export.js").read_text(encoding="utf-8")
    assert f"START_DATE = '{cfg['start_date']}'" in gee_txt
    assert f"END_DATE   = '{cfg['gee_end_date_exclusive']}'" in gee_txt
    assert "2026" not in gee_txt

    with (PROJECT_ROOT / "data" / "satellite" / "acquisition_metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["date_range"] == f"{cfg['start_date']}/{cfg['end_date']}"


def test_boundary_geometry_and_crs_consistency() -> None:
    cfg = _load_cfg()
    gdf = gpd.read_file(PROJECT_ROOT / cfg["study_boundary"]).to_crs(cfg["target_crs"])
    area_km2 = float(gdf.geometry.area.iloc[0] / 1e6)
    assert 435.0 < area_km2 < 450.0

    with rasterio.open(PROJECT_ROOT / "data" / "satellite" / "Chennai_Sentinel2_L2A_Median_10m.tif") as src:
        assert src.crs.to_string() == cfg["target_crs"]
        assert src.res == (cfg["target_resolution"], cfg["target_resolution"])


def test_raster_alignment_across_corrected_outputs() -> None:
    cfg = _load_cfg()
    s2 = PROJECT_ROOT / "data" / "satellite" / "Chennai_Sentinel2_L2A_Median_10m.tif"
    wc = PROJECT_ROOT / cfg["reference_raster"]
    out_rasters = PROJECT_ROOT / cfg["output_directory"] / "rasters"
    assert verify_raster_alignment(s2, wc)
    for tif in out_rasters.glob("*.tif"):
        assert verify_raster_alignment(s2, tif)


def test_reference_year_metadata_and_spatial_split_leakage() -> None:
    cfg = _load_cfg()
    stats_dir = PROJECT_ROOT / cfg["output_directory"] / "statistics"
    comp_df = pd.read_csv(stats_dir / "comparative_accuracy.csv")
    assert int(comp_df["reference_year"].iloc[0]) == int(cfg["reference_year"])
    assert "not field-verified ground-truth" in str(comp_df["metric_interpretation"].iloc[0]).lower()

    dev_df = pd.read_csv(PROJECT_ROOT / "data" / "samples" / "development_samples_70pct.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "samples" / "testing_samples_30pct.csv")
    sep = verify_spatial_separation(dev_df, test_df)
    assert sep["overlapping_blocks"] == 0
    assert sep["min_dev_test_spacing_m"] >= 80.0


def test_confusion_matrix_accuracy_and_area_calculations() -> None:
    cfg = _load_cfg()
    stats_dir = PROJECT_ROOT / cfg["output_directory"] / "statistics"
    rasters_dir = PROJECT_ROOT / cfg["output_directory"] / "rasters"
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "samples" / "testing_samples_30pct.csv")
    sel_thr = float(pd.read_csv(stats_dir / "selected_ndvi_threshold.csv")["selected_threshold"].iloc[0])

    y_true = test_df["class_id"].to_numpy(dtype=int)
    y_pred = (test_df["NDVI"].to_numpy(dtype=float) > sel_thr).astype(int)
    m = compute_method_metrics(y_true, y_pred, "NDVI Thresholding")

    comp_df = pd.read_csv(stats_dir / "comparative_accuracy.csv")
    ndvi_row = comp_df[comp_df["method"] == "NDVI Thresholding"].iloc[0]
    assert np.isclose(m["overall_accuracy"], float(ndvi_row["overall_accuracy"]))
    assert np.isclose(m["cohens_kappa"], float(ndvi_row["cohens_kappa"]))
    assert np.isclose(m["vegetation_producers_accuracy"], m["vegetation_recall"])
    assert np.isclose(m["vegetation_users_accuracy"], m["vegetation_precision"])

    area_df = pd.read_csv(stats_dir / "area_statistics.csv")
    with rasterio.open(rasters_dir / "NDVI_Threshold_Classification.tif") as src:
        ndvi_cls = src.read(1)
    veg_px = int((ndvi_cls == 1).sum())
    ndvi_area_row = area_df[(area_df["method"] == "NDVI Thresholding") & (area_df["class_id"] == 1)].iloc[0]
    assert veg_px == int(ndvi_area_row["pixel_count"])
    assert np.isclose(veg_px * 100.0 / 1e6, float(ndvi_area_row["area_km2"]))


def test_output_provenance_log_exists() -> None:
    cfg = _load_cfg()
    log_path = PROJECT_ROOT / cfg["output_directory"] / "statistics" / "corrected_pipeline_execution.log"
    assert log_path.exists()
    txt = log_path.read_text(encoding="utf-8")
    assert "OP_PROVENANCE" in txt
    assert "Step 12/12: Corrected workflow completed successfully" in txt
