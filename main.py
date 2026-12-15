"""
Main Automated Execution Workflow for Project P5 (Corrected Scientific Pipeline):
Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning
for Vegetation Mapping Using Sentinel-2 Satellite Imagery and Geospatial Analysis.

Study Area: Chennai, Tamil Nadu, India.
Reads authoritative parameters from config/project_config.yaml and writes
corrected outputs to outputs/corrected/ while preserving original baseline outputs.
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from accuracy_evaluation import evaluate_methods_on_test_set, verify_spatial_separation
from area_statistics import compute_area_statistics, vectorize_classification
from config_loader import generate_gee_script, load_project_config
from ndvi_classification import (
    analyze_ndvi_distribution,
    classify_ndvi_array,
    evaluate_candidate_thresholds,
    export_classification_raster,
)
from preprocessing import (
    MissingInputError,
    load_and_preprocess_satellite,
    validate_inputs,
    verify_raster_alignment,
)
from random_forest import (
    PREDICTOR_COLUMNS,
    compute_feature_importance,
    predict_raster_random_forest,
    train_random_forest,
)
from sample_preparation import prepare_reference_samples
from spectral_indices import calculate_all_indices, export_spectral_indices
from visualization import generate_all_visualizations


def setup_logging(log_files: list[Path]) -> None:
    """Configure console and file logging to all target log paths."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    for lf in log_files:
        lf.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(lf, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def _log_op(
    logger: logging.Logger,
    op_name: str,
    t_start_iso: str,
    t0: float,
    inputs: list[str],
    outputs: list[str],
    dataset_id: str,
    params: str,
    status: str = "SUCCESS",
) -> None:
    t_end_iso = datetime.now(timezone.utc).isoformat()
    elapsed = time.perf_counter() - t0
    logger.info(
        "OP_PROVENANCE | op=%s | status=%s | start=%s | end=%s | duration_s=%.3f | dataset=%s | params=%s | inputs=%s | outputs=%s",
        op_name,
        status,
        t_start_iso,
        t_end_iso,
        elapsed,
        dataset_id,
        params,
        inputs,
        outputs,
    )


def run_pipeline() -> None:
    """Execute the complete corrected P5 vegetation classification & comparison workflow."""
    cfg = load_project_config(PROJECT_ROOT)
    generate_gee_script(PROJECT_ROOT, cfg)

    data_dir = PROJECT_ROOT / "data"
    satellite_tif = data_dir / "satellite" / "Chennai_Sentinel2_L2A_Median_10m.tif"
    boundary_geojson = PROJECT_ROOT / cfg["study_boundary"]
    tn_geojson = PROJECT_ROOT / cfg.get("tamil_nadu_boundary", "data/boundaries/tamil_nadu_boundary.geojson")
    worldcover_tif = PROJECT_ROOT / cfg["reference_raster"]

    outputs_dir = PROJECT_ROOT / cfg.get("output_directory", "outputs/corrected")
    rasters_dir = outputs_dir / "rasters"
    stats_dir = outputs_dir / "statistics"
    models_dir = outputs_dir / "models"
    maps_dir = outputs_dir / "maps"
    graphs_dir = outputs_dir / "graphs"
    vectors_dir = outputs_dir / "vectors"

    corrected_log = stats_dir / "corrected_pipeline_execution.log"
    shared_log = PROJECT_ROOT / "outputs" / "statistics" / "corrected_pipeline_execution.log"
    setup_logging([corrected_log, shared_log])
    logger = logging.getLogger("P5_Corrected")
    t_pipeline_start = time.perf_counter()
    logger.info(
        "Starting corrected P5 pipeline | period=%s to %s | crs=%s | res=%.1fm | ref=%s (%s)",
        cfg["start_date"],
        cfg["end_date"],
        cfg["target_crs"],
        float(cfg["target_resolution"]),
        cfg["reference_dataset"],
        cfg["reference_year"],
    )

    # Step 1: Validate input files
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 1/12: Validating mandatory input files...")
    try:
        validate_inputs(satellite_tif, boundary_geojson, worldcover_tif)
    except MissingInputError as exc:
        logger.error("Input validation failed:\n%s", exc)
        raise SystemExit(1) from exc
    _log_op(
        logger,
        "input_validation",
        t_iso,
        t0,
        [str(satellite_tif), str(boundary_geojson), str(worldcover_tif)],
        [],
        f"{cfg['stac_collection']} + {cfg['reference_dataset']}",
        f"crs={cfg['target_crs']}, res={cfg['target_resolution']}m",
    )

    # Steps 2 & 3: Load satellite imagery & preprocess bands
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Steps 2-3/12: Loading and preprocessing Sentinel-2 imagery...")
    bands, valid_mask, base_profile, meta = load_and_preprocess_satellite(
        satellite_tif=satellite_tif,
        boundary_file=boundary_geojson,
        stats_dir=stats_dir,
    )
    verify_raster_alignment(satellite_tif, worldcover_tif)
    _log_op(
        logger,
        "preprocessing_and_alignment",
        t_iso,
        t0,
        [str(satellite_tif), str(boundary_geojson), str(worldcover_tif)],
        [str(stats_dir / "raster_metadata.json")],
        cfg["stac_collection"],
        f"valid_px={meta['valid_pixels']}, crs={meta['crs']}",
    )

    # Step 4: Calculate spectral indices
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 4/12: Calculating spectral indices (NDVI, SAVI, EVI, NDWI, NDBI)...")
    indices = calculate_all_indices(bands, valid_mask=valid_mask, soil_factor_l=0.5)
    index_paths, index_summary = export_spectral_indices(indices, base_profile, rasters_dir, stats_dir)
    for idx_path in index_paths.values():
        verify_raster_alignment(satellite_tif, idx_path)
    _log_op(
        logger,
        "spectral_indices",
        t_iso,
        t0,
        [str(satellite_tif)],
        [str(p) for p in index_paths.values()] + [str(stats_dir / "spectral_indices_summary.csv")],
        cfg["stac_collection"],
        "soil_factor_L=0.5, indices=NDVI,SAVI,EVI,NDWI,NDBI",
    )

    # Step 5: Prepare independent reference samples (70:30 spatially blocked split)
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 5/12: Preparing spatially separated reference samples...")
    sampling_cfg = cfg["sampling"]
    samples_df, dev_df, test_df = prepare_reference_samples(
        worldcover_tif=worldcover_tif,
        bands=bands,
        indices=indices,
        valid_mask=valid_mask,
        transform=base_profile["transform"],
        crs=base_profile["crs"],
        samples_dir=data_dir / "samples",
        samples_per_class=int(sampling_cfg["samples_per_class"]),
        block_size_m=float(sampling_cfg["block_size_m"]),
        dev_ratio=float(sampling_cfg["dev_ratio"]),
        seed=int(sampling_cfg["seed"]),
    )
    spatial_check = verify_spatial_separation(dev_df, test_df)
    _log_op(
        logger,
        "spatial_block_sampling",
        t_iso,
        t0,
        [str(worldcover_tif)],
        [str(data_dir / "samples" / "reference_samples_all.csv")],
        f"{cfg['reference_dataset']} ({cfg['reference_year']})",
        f"block_size_m={sampling_cfg['block_size_m']}, overlap={spatial_check['overlapping_blocks']}, min_spacing_m={spatial_check['min_dev_test_spacing_m']}",
    )

    # Step 6: Train & evaluate Method 1 (NDVI Threshold Classification)
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    ndvi_stats = analyze_ndvi_distribution(indices["NDVI"], stats_dir)
    selected_threshold, sens_df = evaluate_candidate_thresholds(
        dev_df=dev_df,
        stats_dir=stats_dir,
        selection_metric="f1",
    )
    ndvi_train_time = time.perf_counter() - t0

    t0_ndvi_pred = time.perf_counter()
    ndvi_cls = classify_ndvi_array(indices["NDVI"], threshold=selected_threshold, valid_mask=valid_mask)
    ndvi_tif = export_classification_raster(
        ndvi_cls,
        base_profile,
        rasters_dir / "NDVI_Threshold_Classification.tif",
        description="NDVI_Threshold_Classification",
    )
    ndvi_pred_time = time.perf_counter() - t0_ndvi_pred
    verify_raster_alignment(satellite_tif, ndvi_tif)
    _log_op(
        logger,
        "ndvi_threshold_classification",
        t_iso,
        t0,
        [str(index_paths["NDVI"])],
        [str(ndvi_tif), str(stats_dir / "selected_ndvi_threshold.csv")],
        cfg["stac_collection"],
        f"selected_threshold={selected_threshold}",
    )

    # Step 7: Train & evaluate Method 2 (Random Forest Classification)
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 7/12: Training Random Forest classifier (11 predictors)...")
    rf_model, cv_df = train_random_forest(
        dev_df=dev_df,
        feature_cols=PREDICTOR_COLUMNS,
        models_dir=models_dir,
        stats_dir=stats_dir,
        tune_on_dev=True,
    )
    rf_train_time = time.perf_counter() - t0

    rf_ndvi_only = RandomForestClassifier(n_estimators=100, random_state=int(sampling_cfg["seed"]), n_jobs=-1)
    rf_ndvi_only.fit(dev_df[["NDVI"]].to_numpy(), dev_df["class_id"].to_numpy())
    _log_op(
        logger,
        "random_forest_training",
        t_iso,
        t0,
        [str(data_dir / "samples" / "development_samples_70pct.csv")],
        [str(models_dir / "random_forest_vegetation.joblib"), str(stats_dir / "rf_dev_cv_tuning.csv")],
        f"{cfg['reference_dataset']} ({cfg['reference_year']})",
        f"predictors={len(PREDICTOR_COLUMNS)}, oob_score={rf_model.oob_score_:.4f}",
    )

    # Step 8: Generate Random Forest spatial classification map
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 8/12: Generating Random Forest spatial classification raster...")
    rf_tif = rasters_dir / "Vegetation_RF_Classification.tif"
    rf_cls = predict_raster_random_forest(
        rf_model=rf_model,
        bands=bands,
        indices=indices,
        valid_mask=valid_mask,
        base_profile=base_profile,
        out_path=rf_tif,
        feature_cols=PREDICTOR_COLUMNS,
    )
    rf_pred_time = time.perf_counter() - t0
    verify_raster_alignment(satellite_tif, rf_tif)
    _log_op(
        logger,
        "random_forest_prediction",
        t_iso,
        t0,
        [str(models_dir / "random_forest_vegetation.joblib")],
        [str(rf_tif)],
        cfg["stac_collection"],
        f"predictors={len(PREDICTOR_COLUMNS)}",
    )

    # Step 9: Reference-based agreement metrics & feature importance
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 9/12: Computing reference-based agreement metrics and feature importance...")
    comp_df, cms = evaluate_methods_on_test_set(
        test_df=test_df,
        ndvi_threshold=selected_threshold,
        rf_model=rf_model,
        feature_cols=PREDICTOR_COLUMNS,
        stats_dir=stats_dir,
        rf_ndvi_only_model=rf_ndvi_only,
        dev_df=dev_df,
        reference_dataset=cfg["reference_dataset"],
        reference_year=int(cfg["reference_year"]),
    )
    imp_df = compute_feature_importance(
        rf_model=rf_model,
        test_df=test_df,
        feature_cols=PREDICTOR_COLUMNS,
        stats_dir=stats_dir,
    )
    timing_df = pd.DataFrame(
        [
            {
                "method": "NDVI Thresholding",
                "training_or_tuning_sec": round(ndvi_train_time, 4),
                "spatial_prediction_sec": round(ndvi_pred_time, 4),
                "total_sec": round(ndvi_train_time + ndvi_pred_time, 4),
            },
            {
                "method": "Random Forest (11 predictors)",
                "training_or_tuning_sec": round(rf_train_time, 4),
                "spatial_prediction_sec": round(rf_pred_time, 4),
                "total_sec": round(rf_train_time + rf_pred_time, 4),
            },
        ]
    )
    timing_df.to_csv(stats_dir / "processing_time_comparison.csv", index=False)

    # Copy data_source_comparison.csv into corrected stats_dir as well
    src_cmp = PROJECT_ROOT / "outputs" / "statistics" / "data_source_comparison.csv"
    if src_cmp.exists():
        shutil.copy2(src_cmp, stats_dir / "data_source_comparison.csv")

    _log_op(
        logger,
        "accuracy_and_importance_evaluation",
        t_iso,
        t0,
        [str(data_dir / "samples" / "testing_samples_30pct.csv")],
        [
            str(stats_dir / "comparative_accuracy.csv"),
            str(stats_dir / "confusion_matrices.csv"),
            str(stats_dir / "classification_reports.csv"),
            str(stats_dir / "validation_summary.csv"),
            str(stats_dir / "feature_importance.csv"),
        ],
        f"{cfg['reference_dataset']} ({cfg['reference_year']})",
        f"test_samples={len(test_df)}",
    )

    # Step 10: Vegetation area analysis & spatial vectorization
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 10/12: Calculating area statistics, spatial agreement, and vector outputs...")
    area_df, agree_df = compute_area_statistics(
        ndvi_cls=ndvi_cls,
        rf_cls=rf_cls,
        transform=base_profile["transform"],
        stats_dir=stats_dir,
        rasters_dir=rasters_dir,
        base_profile=base_profile,
    )
    gpkg_ndvi = vectorize_classification(
        ndvi_cls,
        base_profile["transform"],
        base_profile["crs"],
        vectors_dir / "NDVI_Threshold_Vegetation.gpkg",
        "NDVI Thresholding",
    )
    gpkg_rf = vectorize_classification(
        rf_cls,
        base_profile["transform"],
        base_profile["crs"],
        vectors_dir / "RandomForest_Vegetation.gpkg",
        "Random Forest",
    )
    _log_op(
        logger,
        "area_statistics_and_vectorization",
        t_iso,
        t0,
        [str(ndvi_tif), str(rf_tif)],
        [str(stats_dir / "area_statistics.csv"), str(gpkg_ndvi), str(gpkg_rf)],
        cfg["stac_collection"],
        f"pixel_area_m2={meta['pixel_area_m2']}",
    )

    # Step 11: Generate all required maps & visualizations
    t0, t_iso = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    logger.info("Step 11/12: Generating cartographic maps and analytical visualizations...")
    viz_paths = generate_all_visualizations(
        bands=bands,
        indices=indices,
        valid_mask=valid_mask,
        ndvi_cls=ndvi_cls,
        rf_cls=rf_cls,
        ndvi_stats=ndvi_stats,
        sens_df=sens_df,
        selected_threshold=selected_threshold,
        samples_df=samples_df,
        comp_df=comp_df,
        cms=cms,
        imp_df=imp_df,
        area_df=area_df,
        agree_df=agree_df,
        boundary_geojson=boundary_geojson,
        tn_geojson=tn_geojson if tn_geojson.exists() else None,
        base_profile=base_profile,
        maps_dir=maps_dir,
        graphs_dir=graphs_dir,
    )
    _log_op(
        logger,
        "visualization_generation",
        t_iso,
        t0,
        [str(ndvi_tif), str(rf_tif), str(stats_dir / "comparative_accuracy.csv")],
        [str(p) for p in viz_paths],
        f"{cfg['stac_collection']} + {cfg['reference_dataset']} ({cfg['reference_year']})",
        f"total_figures={len(viz_paths)}",
    )

    elapsed = time.perf_counter() - t_pipeline_start
    logger.info(
        "Step 12/12: Corrected workflow completed successfully in %.2f s (%d visual outputs). Outputs at %s",
        elapsed,
        len(viz_paths),
        outputs_dir,
    )


if __name__ == "__main__":
    run_pipeline()
