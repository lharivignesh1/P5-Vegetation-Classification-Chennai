# Pipeline Consistency Report — Project P5

**Date:** 2026-12-14  
**Authoritative Configuration:** `config/project_config.yaml`  
**Generator Module:** `src/config_loader.py`

---

## 1. Configuration Unification

All core project parameters are now defined in a single authoritative YAML file (`config/project_config.yaml`) and consumed programmatically by:
1. **Python Pipeline (`main.py` & `src/data_acquisition.py`):** Loads `start_date`, `end_date`, `cloud_threshold`, `target_crs`, `target_resolution`, `required_bands`, `reference_dataset`, `reference_year`, `study_boundary`, `sampling.*`, and `output_directory` directly from `config/project_config.yaml`.
2. **Google Earth Engine Script (`gee/satellite_data_export.js`):** Auto-generated from `config/project_config.yaml` via `src/config_loader.py:generate_gee_script()`. Manual editing of duplicated parameters in JS is eliminated.

---

## 2. Parameter-by-Parameter Verification

| Parameter | `config/project_config.yaml` | Python Pipeline (`main.py` / `data_acquisition.py`) | GEE Script (`gee/satellite_data_export.js`) | Status |
|---|---|---|---|---|
| **Start Date** | `2025-01-01` | `2025-01-01` | `2025-01-01` | **MATCH** |
| **End Date** | `2025-03-31` (STAC) / `2025-04-01` (GEE excl.) | `2025-03-31` (inclusive STAC) | `2025-04-01` (exclusive `filterDate`) | **MATCH** |
| **Study Boundary** | `data/boundaries/chennai_boundary.geojson` | `chennai_boundary.geojson` (`441.022 km²`) | Option 1: Uploaded `chennai_boundary` asset | **MATCH** |
| **CRS** | `EPSG:32644` | `EPSG:32644` | `EPSG:32644` | **MATCH** |
| **Spatial Resolution** | `10.0 m` | `10.0 m` (`2164 × 4235`) | `scale: 10` | **MATCH** |
| **Spectral Bands** | `B2, B3, B4, B8, B11, B12` | `B2, B3, B4, B8, B11, B12` | `['B2', 'B3', 'B4', 'B8', 'B11', 'B12']` | **MATCH** |
| **Cloud Threshold** | `< 20.0%` | `eo:cloud_cover < 20.0` | `CLOUDY_PIXEL_PERCENTAGE < 20` | **MATCH** |
| **Reference Dataset** | `ESA WorldCover 10m v200` (`2021`) | `Chennai_ESA_WorldCover_10m.tif` (`2021`) | `ESA/WorldCover/v200` (`2021`) | **MATCH** |
| **Output Prefix** | `Chennai_Sentinel2_L2A_Median_10m` | `Chennai_Sentinel2_L2A_Median_10m.tif` | `Chennai_Sentinel2_L2A_Median_10m` | **MATCH** |

---

## 3. Documented Differences

1. **Inclusive vs. Exclusive End Date:** STAC `datetime="2025-01-01/2025-03-31"` is inclusive of `2025-03-31`, whereas Earth Engine `ee.ImageCollection.filterDate(start, end)` is exclusive of `end` and therefore uses `gee_end_date_exclusive: "2025-04-01"`. Both cover the exact same Jan 1 – Mar 31, 2025 window.
2. **Processing Baseline Offset Handling:** Planetary Computer STAC scenes (Processing Baseline `05.11`) require applying the `-0.1` BOA reflectance offset (`(DN * 0.0001) - 0.1`), which `src/data_acquisition.py` applies explicitly; `COPERNICUS/S2_SR_HARMONIZED` in GEE pre-harmonizes the offset so only `* 0.0001` is applied in JS.
3. **SWIR Resampling:** `B11` and `B12` have native `20 m` resolution and are resampled to `10 m` solely for grid alignment.
