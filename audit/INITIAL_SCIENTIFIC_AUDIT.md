# Initial Scientific Audit — Project P5

**Project:** Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning for Vegetation Mapping Using Sentinel-2 Satellite Imagery — Chennai, Tamil Nadu, India  
**Audit Date:** 2026-12-14  
**Baseline Preserved At:** `NASA_baseline/P5_Vegetation_Classification/` (and original archive `NASAgpt.zip`)

---

## 1. Existing Implementation Overview

The project is structured under `NASA/P5_Vegetation_Classification/` with:
- **Orchestration:** `main.py` (12-step automated pipeline)
- **GEE Script:** `gee/satellite_data_export.js`
- **Source Modules (`src/`):** `data_acquisition.py`, `preprocessing.py`, `spectral_indices.py`, `sample_preparation.py`, `ndvi_classification.py`, `random_forest.py`, `accuracy_evaluation.py`, `area_statistics.py`, `visualization.py`, `build_flowchart.py`, `build_notebook.py`, `build_report.py`, `build_presentation.py`
- **Tests (`tests/`):** `test_indices.py`, `test_classification.py` (8 existing unit tests, all passing via `python -m pytest -v tests/`)
- **Outputs (`outputs/`):** 6 GeoTIFF rasters + 5 index GeoTIFFs, 2 GeoPackage vectors, 1 Joblib Random Forest model, 12 CSV/JSON/log files in `outputs/statistics/`, 18 maps/graphs (`outputs/maps/`, `outputs/graphs/`), `notebooks/P5_Complete_Analysis.ipynb`, `report/Project_Report.{docx,pdf}`, and `presentation/P5_Presentation.pptx`.

---

## 2. Verified Data Sources & Spatial Parameters

1. **Study Boundary (`data/boundaries/chennai_boundary.geojson` & `.shp`):**
   - Source: OSM Nominatim (`Chennai District, Tamil Nadu, India`)
   - WGS84 Bounds: `[80.1339233, 12.8519771, 80.3328982, 13.235158]`
   - Area in `EPSG:32644`: `441.022 km²`
2. **Satellite Imagery (`data/satellite/Chennai_Sentinel2_L2A_Median_10m.tif` & `acquisition_metadata.json`):**
   - Actual Source: Copernicus Sentinel-2 Level-2A Surface Reflectance acquired via **Microsoft Planetary Computer STAC API** (`sentinel-2-l2a`), NOT Google Earth Engine.
   - Actual Acquisition Period: `2025-01-01` to `2025-03-31` (8 scenes across MGRS tiles `44PLV` and `44PMV`, processing baseline `05.11`, cloud cover `< 20%`, SCL cloud/shadow masked).
   - CRS & Grid: `EPSG:32644` (WGS 84 / UTM Zone 44N), `10.0 m × 10.0 m` (`100 m²/pixel`), dimensions `2164 × 4235`.
   - Bands: `B2, B3, B4, B8, B11, B12` (`B11` and `B12` bilinearly resampled from native `20 m` to `10 m` grid).
   - Coverage: `4,410,240` AOI pixels, `4,410,230` valid pixels (`10` invalid AOI pixels).
3. **Reference Land-Cover Raster (`data/samples/Chennai_ESA_WorldCover_10m.tif`):**
   - Source: ESA WorldCover 10 m v200 (**2021**), aligned to the `2164 × 4235` `EPSG:32644` Sentinel-2 grid.
   - Classes present in Chennai: `10` Tree cover, `20` Shrubland, `30` Grassland, `40` Cropland, `50` Built-up, `60` Bare/sparse, `80` Permanent water bodies, `90` Herbaceous wetland (`95` Mangroves has 0 pixels).
4. **Reference Samples (`data/samples/*.csv`, `reference_samples.geojson`):**
   - `890` total samples (`608` development across `86` `2 km × 2 km` blocks: `301` Veg, `307` Non-Veg; `282` testing across `45` blocks: `139` Veg, `143` Non-Veg).
   - Spatial block overlap: `0` overlapping blocks; minimum Euclidean distance between dev and test points: `107.70 m` (enforced minimum spacing `80 m` / `8` pixels within homogeneous `3×3` WorldCover patches).
5. **Existing Baseline Results (on 282 held-out ESA WorldCover 2021 samples):**
   - NDVI Thresholding (`> 0.30`): OA = `78.01%`, Veg F1 = `0.7578`, Balanced Acc = `0.7790`, Kappa = `0.5592`, Veg Area = `190.37 km²` (`43.17%`).
   - Random Forest (11 predictors, `RF_300_depth20_leaf2`): OA = `82.98%`, Veg F1 = `0.8168`, Balanced Acc = `0.8289`, Kappa = `0.6590`, Veg Area = `181.96 km²` (`41.26%`).
   - Random Forest (NDVI only): OA = `74.82%`, Veg F1 = `0.7418`, Balanced Acc = `0.7480`, Kappa = `0.4962`.

---

## 3. Identified Scientific & Technical Problems

1. **Issue 1 — Google Earth Engine Date, Geometry & Execution Discrepancy:**
   - `gee/satellite_data_export.js` specifies `START_DATE = '2026-01-01'` and `END_DATE = '2026-03-31'` (wrong year `2026` vs actual `2025`, and Earth Engine `filterDate` end date is exclusive so `2025-04-01` is required to include `2025-03-31`).
   - `gee/satellite_data_export.js` uses a rectangular fallback geometry `[80.10, 12.88, 80.33, 13.23]` instead of the exact Chennai administrative boundary (`data/boundaries/chennai_boundary.geojson`), which cuts off the southern portion (`12.852°N`) and misrepresents the AOI.
   - Local GEE authentication (`ee.Initialize()`) is not configured; therefore GEE execution has not occurred and must be clearly distinguished from the actual Microsoft Planetary Computer STAC acquisition.
2. **Issue 2 — Reference Data Temporal Mismatch (2021 vs 2025):**
   - Sentinel-2 imagery is from **Jan–Mar 2025**, whereas ESA WorldCover v200 represents **2021** land cover (a 4-year temporal gap during which urban expansion or vegetation loss/gain in Chennai may have occurred).
   - Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`) for Jan–Mar 2025 requires GEE authentication; Planetary Computer `io-lulc-annual-v02` only extends through 2023. Thus, ESA WorldCover 2021 must be retained as a historical reference with the temporal mismatch explicitly documented as a core scientific limitation.
3. **Issue 3 — Accuracy Assessment Terminology & Reporting Gaps:**
   - Accuracy metrics must be explicitly framed as **"Agreement with spatially held-out ESA WorldCover-derived reference samples (2021)"**, never as field-verified ground-truth accuracy.
   - `accuracy_evaluation.py` should also explicitly output Producer's Accuracy, User's Accuracy, Class-wise Accuracy, and a consolidated `validation_summary.csv`.
   - Existing `area_statistics.py` correctly computes area from actual valid pixel counts (`4,410,230 × 100 m²`), which will be verified and preserved.
4. **Issue 4 — Lack of Single Authoritative Configuration (GEE & Python Consistency):**
   - Parameters (`start_date`, `end_date`, `target_crs`, `target_resolution`, `cloud_threshold`, `required_bands`, `reference_dataset`, `reference_year`) are duplicated across `main.py`, `src/data_acquisition.py`, `src/preprocessing.py`, and `gee/satellite_data_export.js` without a central `config/project_config.yaml`.

---

## 4. Required Corrections & Files Affected

- **Add `config/project_config.yaml`** as the single source of truth, plus a generator/sync mechanism for `gee/satellite_data_export.js` and `audit/PIPELINE_CONSISTENCY_REPORT.md`.
- **Update `gee/satellite_data_export.js`** with `2025-01-01` to `2025-04-01`, exact Chennai boundary options (Option 1: uploaded `chennai_boundary` EE asset; Option 2: verified EE boundary dataset comparison), `COPERNICUS/S2_SR_HARMONIZED`, `SCL + QA60` masking, `EPSG:32644`, 10 m grid, and SWIR resampling documentation.
- **Create `audit/GEE_EXECUTION_STATUS.md`** documenting GEE auth status (pending), STAC vs GEE distinction, and `outputs/statistics/data_source_comparison.csv` schema/status.
- **Update `src/accuracy_evaluation.py`, `src/visualization.py`, `src/build_notebook.py`, `src/build_report.py`, `src/build_presentation.py`, `main.py`** to:
  - Read from `config/project_config.yaml`.
  - Output corrected artifacts under `outputs/corrected/` and `reports/` while preserving original `outputs/` and `NASA_baseline/`.
  - Enforce accurate 2025 imagery / 2021 reference terminology, Producer's/User's accuracy, and full provenance logging (`outputs/corrected/statistics/corrected_pipeline_execution.log` and `outputs/statistics/corrected_pipeline_execution.log`).
- **Create `scripts/validate_final_project.py`** and **expand `tests/`** to verify all 20 QC checks and generate `audit/FINAL_QUALITY_CONTROL_REPORT.md`.

---

## 5. Preserved Original Assets

All original inputs, baseline outputs, models, rasters, vectors, logs, notebook, report, and presentation are preserved untouched in `NASA_baseline/P5_Vegetation_Classification/` and in `outputs/` (with corrected outputs written to `outputs/corrected/` and `reports/`).
