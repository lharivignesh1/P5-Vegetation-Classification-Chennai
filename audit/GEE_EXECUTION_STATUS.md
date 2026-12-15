# Google Earth Engine (GEE) Execution Status — Project P5

**Audit Date:** 2026-12-14  
**GEE Execution Status:** **PENDING (Local Authentication Unavailable)**  
**Actual Executed Acquisition Workflow:** **Microsoft Planetary Computer STAC API** (`src/data_acquisition.py`)

---

## 1. Authentication Check Result

Running `ee.Initialize()` in the project Python environment (`Python 3.14.2`, `earthengine-api`) returned:

```text
EEException: Please authorize access to your Earth Engine account by running
earthengine authenticate
in your command line, or ee.Authenticate() in Python, and then retry.
```

Accordingly:
- Google Earth Engine **was NOT executed** in this environment.
- No fabricated GEE execution logs or simulated GEE export files have been created.
- All Sentinel-2 imagery used in the project (`data/satellite/Chennai_Sentinel2_L2A_Median_10m.tif`) was acquired via **Microsoft Planetary Computer STAC** (`sentinel-2-l2a`), as recorded in `data/satellite/acquisition_metadata.json`.

---

## 2. Distinction Between Workflows

| Workflow | Status | Role in Project P5 |
|---|---|---|
| **1. Microsoft Planetary Computer STAC (`src/data_acquisition.py`)** | **EXECUTED & VERIFIED** | Actual source of `Chennai_Sentinel2_L2A_Median_10m.tif` (8 scenes, `2025-01-01` to `2025-03-31`, `EPSG:32644`, 10 m) and `Chennai_ESA_WorldCover_10m.tif` (2021). |
| **2. Google Earth Engine (`gee/satellite_data_export.js`)** | **CORRECTED, PENDING EXECUTION** | Corrected from `2026-01-01/2026-03-31` and rectangular fallback to `2025-01-01` to `2025-04-01` (exclusive end) and exact Chennai boundary asset; ready for user execution once authenticated. |
| **3. Local Python Processing (`main.py`)** | **EXECUTED & VERIFIED** | Performs preprocessing, spectral indices, spatial-block sampling, NDVI thresholding, Random Forest training/prediction, accuracy evaluation, area statistics, and visualization. |

---

## 3. Corrections Applied to `gee/satellite_data_export.js`

1. **Date Range:** Updated from `'2026-01-01'`–`'2026-03-31'` to `START_DATE = '2025-01-01'` and `END_DATE = '2025-04-01'` (exclusive end date for `ee.ImageCollection.filterDate()`), matching the actual `2025-01-01` to `2025-03-31` STAC acquisition.
2. **Study Area:** Replaced the approximate rectangular fallback (`[80.10, 12.88, 80.33, 13.23]`) with:
   - **Option 1 (Recommended):** Uploaded exact Chennai administrative boundary asset (`data/boundaries/chennai_boundary.geojson` / `.shp`, `441.02 km²`).
   - **Option 2 (Built-in EE Dataset):** `FAO/GAUL/2015/level2` (`Tamil Nadu` / `Chennai`), with explicit warning that GAUL 2015 represents the pre-expansion core district (~174 km²) and must not be silently substituted for the 441.02 km² study boundary.
3. **Collection & Masking:** Verified `COPERNICUS/S2_SR_HARMONIZED`, `< 20%` `CLOUDY_PIXEL_PERCENTAGE`, `QA60` (bits 10 & 11) + `SCL` (excluding `0, 1, 3, 8, 9, 10, 11`), scaling by `0.0001`, median compositing, and `EPSG:32644` export at `10 m`.
4. **SWIR Resolution Note:** Explicitly documented that `B11` and `B12` have native `20 m` resolution and exporting at `10 m` is grid alignment only.
5. **Single Source of Truth:** Generated directly from `config/project_config.yaml` via `src/config_loader.py`.

---

## 4. Authentication & Execution Guide (For User)

To execute the GEE workflow and compare outputs against STAC:
1. Run `earthengine authenticate` and `earthengine set_project YOUR_GEE_CLOUD_PROJECT_ID`.
2. Upload `data/boundaries/chennai_boundary.shp` (with `.dbf`, `.shx`, `.prj`) to Earth Engine Assets as `projects/YOUR_GEE_CLOUD_PROJECT_ID/assets/chennai_boundary`.
3. Update `gee_asset_id` in `config/project_config.yaml` and regenerate `gee/satellite_data_export.js`.
4. Paste `gee/satellite_data_export.js` into [GEE Code Editor](https://code.earthengine.google.com/), run the script, and execute the Drive export task `Chennai_Sentinel2_L2A_Median_10m`.
5. Once downloaded, compare against `data/satellite/Chennai_Sentinel2_L2A_Median_10m.tif` and update `outputs/statistics/data_source_comparison.csv`.
