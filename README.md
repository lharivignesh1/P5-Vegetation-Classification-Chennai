# 🌿 Project P5: Comparative Assessment of NDVI Thresholding and Random Forest for Urban Vegetation Mapping

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Satellite](https://img.shields.io/badge/Sentinel--2-L2A%2010m-005596)](https://dataspace.copernicus.eu/)
[![ML](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![CRS](https://img.shields.io/badge/CRS-EPSG%3A32644%20(UTM%2044N)-2E8B57)](#study-area--dataset)
[![QC](https://img.shields.io/badge/Quality%20Control-20%2F20%20Checks%20Passed-brightgreen)](audit/FINAL_QUALITY_CONTROL_REPORT.md)

A reproducible remote-sensing and machine-learning pipeline comparing single-index **NDVI thresholding** against multi-feature supervised **Random Forest classification** (6 Sentinel-2 bands + 5 spectral indices) for binary vegetation vs. non-vegetation mapping across **Chennai, Tamil Nadu, India** (`441.023 km²` at `10 m` spatial resolution).

---

## 📋 Table of Contents

- [Overview & Study Area](#overview--study-area)
- [Methodology](#methodology)
- [Key Results](#key-results)
- [Visual Highlights](#visual-highlights)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Deliverables & Reports](#deliverables--reports)
- [Limitations & Notes](#limitations--notes)

---

## 🌍 Overview & Study Area

Urban vegetation mapping in dense, heterogeneous coastal cities like Chennai is challenging for single-index thresholds due to mixed pixels, soil/built-up background brightness, and coastal water/wetland confusion.

| Parameter | Specification |
|---|---|
| **Study Area** | Chennai, Tamil Nadu, India (`441.023 km²`, `4,410,230` valid pixels) |
| **Satellite Imagery** | Copernicus Sentinel-2 Level-2A (`COPERNICUS/S2_SR_HARMONIZED` / `sentinel-2-l2a`) |
| **Acquisition Window** | `2025-01-01` to `2025-03-31` (post-Northeast Monsoon dry season, `< 20%` cloud cover) |
| **Spatial Grid** | `10 m` resolution, `EPSG:32644` (WGS 84 / UTM Zone 44N), shape `4235 × 2164` |
| **Predictors (11 total)** | 6 bands (`B2`, `B3`, `B4`, `B8`, `B11`, `B12`) + 5 indices (`NDVI`, `SAVI`, `EVI`, `NDWI`, `NDBI`) |
| **Reference Dataset** | ESA WorldCover 10 m v200 (`2021`) |

<p align="center">
  <img src="outputs/corrected/maps/01_chennai_study_area_map.png" alt="Chennai Study Area Map" width="75%">
</p>

---

## 🔬 Methodology

1. **Data Acquisition & Preprocessing** — Downloads cloud-masked (`SCL`) Sentinel-2 L2A scenes over Chennai via Microsoft Planetary Computer STAC (or Google Earth Engine), harmonizes Processing Baseline `>= 04.00` BOA reflectance offsets, bilinearly resamples 20 m SWIR bands (`B11`, `B12`) to the 10 m UTM 44N grid, and clips to the Chennai boundary.
2. **Spectral Index Computation** — Derives `NDVI`, `SAVI` (`L = 0.5`), `EVI`, `NDWI`, and `NDBI` rasters.
3. **Spatially Blocked Sampling (70:30 Split)** — Extracts `890` stratified samples (`450` target per class, minimum `8 px` spacing) partitioned into `2,000 m × 2,000 m` spatial blocks (`seed = 42`):
   - **Development set:** `608` samples across `86` spatial blocks (`70%`)
   - **Independent test set:** `282` samples across `45` spatial blocks (`30%`, **0 block overlap**)
4. **Model Training & Threshold Tuning** —
   - **NDVI Thresholding:** Sweeps thresholds on the development set and selects `NDVI > 0.30` (maximizing Vegetation F1 = `0.8313`, Dev OA = `84.05%`).
   - **Random Forest:** Trained on the 11 predictors using spatial-block cross-validation on the development set, alongside an NDVI-only RF ablation baseline.
5. **Evaluation & Vectorization** — Evaluates all models on the same held-out `282`-sample test set, computes pixel-level spatial agreement, and exports GeoTIFF rasters, GeoPackage polygons, statistics CSVs, and 19 publication-grade maps/charts.

<p align="center">
  <img src="outputs/corrected/graphs/00_methodology_flowchart.png" alt="Methodology Flowchart" width="85%">
</p>

---

## 📊 Key Results

### Classification Accuracy (Independent Spatial-Block Test Set, `n = 282`)

| Method | Overall Accuracy | Vegetation Precision | Vegetation Recall | Vegetation F1 | Macro F1 | Cohen's Kappa | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (11 predictors)** | **82.98%** | **86.99%** | **76.98%** | **0.8168** | **0.8289** | **0.6590** | `23.11 s` |
| **NDVI Thresholding (`> 0.30`)** | 78.01% | 82.91% | 69.78% | 0.7578 | 0.7783 | 0.5592 | `0.76 s` |
| **Random Forest (NDVI only)** | 74.82% | 75.00% | 73.38% | 0.7418 | 0.7481 | 0.4962 | — |

- **+4.96 percentage points** higher Overall Accuracy and **+0.0997** higher Cohen's Kappa for 11-predictor Random Forest over NDVI thresholding.
- Confusion matrices (`[[TN, FP], [FN, TP]]`):
  - **Random Forest (11 predictors):** `[[127, 16], [32, 107]]`
  - **NDVI Thresholding:** `[[123, 20], [42, 97]]`
  - **Random Forest (NDVI only):** `[[109, 34], [37, 102]]`

### Mapped Vegetation Area & Spatial Agreement (`441.023 km²` Total)

| Method | Vegetation Area | Vegetation % | Non-Vegetation Area | Non-Vegetation % |
|---|---:|---:|---:|---:|
| **NDVI Thresholding** | `190.37 km²` (`19,036.91 ha`) | 43.17% | `250.65 km²` (`25,065.39 ha`) | 56.83% |
| **Random Forest (11 predictors)** | `181.96 km²` (`18,195.82 ha`) | 41.26% | `259.06 km²` (`25,906.48 ha`) | 58.74% |

- **Total Spatial Agreement:** **92.37%** (`38.40%` both vegetation = `169.35 km²`; `53.98%` both non-vegetation = `238.04 km²`).
- **Disagreement:** **7.63%** (`4.77%` NDVI-only vegetation = `21.02 km²`; `2.86%` RF-only vegetation = `12.61 km²`).
- **Top Predictors:** `NDWI`, `NDVI`, `SAVI`, `EVI`, and `B12` (top 5 by Mean Decrease in Impurity); `B12`, `NDWI`, `NDVI`, `SAVI`, and `NDBI` (top 5 by Permutation Feature Importance).

---

## 🖼️ Visual Highlights

| Accuracy Comparison | Feature Importance |
| :---: | :---: |
| ![Accuracy Comparison](outputs/corrected/graphs/15_accuracy_comparison.png) | ![Feature Importance](outputs/corrected/graphs/16_feature_importance.png) |

| NDVI Classification | Random Forest Classification | Spatial Agreement |
| :---: | :---: | :---: |
| ![NDVI Classification](outputs/corrected/maps/11_ndvi_classification_map.png) | ![RF Classification](outputs/corrected/maps/12_rf_classification_map.png) | ![Spatial Agreement](outputs/corrected/maps/18_spatial_agreement_map.png) |

---

## 📁 Project Structure

```text
P5_Vegetation_Classification/
├── config/
│   └── project_config.yaml         # Single source of truth for study area, dates, bands & sampling
├── data/
│   ├── boundaries/                 # Chennai & Tamil Nadu GeoJSON / Shapefiles
│   ├── satellite/                  # Sentinel-2 L2A 6-band 10m GeoTIFF & acquisition metadata
│   └── samples/                    # ESA WorldCover 10m raster & spatially blocked 70:30 samples
├── gee/
│   └── satellite_data_export.js    # Google Earth Engine Code Editor script
├── notebooks/
│   └── P5_Complete_Analysis.ipynb  # Executed end-to-end analysis notebook
├── src/
│   ├── config_loader.py            # YAML config loader
│   ├── data_acquisition.py         # Sentinel-2 L2A & ESA WorldCover acquisition via STAC
│   ├── preprocessing.py            # CRS/resolution validation, reflectance & AOI masking
│   ├── spectral_indices.py         # NDVI, SAVI, EVI, NDWI, NDBI calculation & export
│   ├── sample_preparation.py       # Spatial-block stratified sampling (70:30 dev/test)
│   ├── ndvi_classification.py      # Distribution analysis, threshold tuning & mapping
│   ├── random_forest.py            # RF training, MDI/PFI importance & raster prediction
│   ├── accuracy_evaluation.py      # Confusion matrix, OA, Precision, Recall, F1, Kappa
│   ├── area_statistics.py          # Area stats (m2/ha/km2), agreement & GPKG vectorization
│   ├── visualization.py            # Cartographic maps & analytical charts (300 DPI)
│   └── build_*.py                  # Generators for flowchart, notebook, DOCX/PDF & PPTX
├── outputs/
│   └── corrected/                  # Verified pipeline outputs (maps, graphs, statistics, rasters, vectors, models)
├── reports/
│   ├── corrected_project_report.pdf
│   └── corrected_project_report.docx
├── presentation/
│   └── corrected_project_presentation.pptx
├── audit/
│   └── FINAL_QUALITY_CONTROL_REPORT.md  # 20/20 automated QC checks passed
├── scripts/
│   └── validate_final_project.py   # End-to-end scientific & consistency audit script
├── tests/
│   ├── test_indices.py
│   ├── test_classification.py
│   └── test_scientific_audit.py
├── main.py                         # Master end-to-end pipeline entry point
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Acquire Satellite Data (Optional — Pre-fetched Composite Included)

By default, `src/data_acquisition.py` fetches Sentinel-2 L2A scenes from Microsoft Planetary Computer's public STAC API (no GEE credentials required):

```bash
python src/data_acquisition.py
```

Alternatively, run `gee/satellite_data_export.js` in the [Google Earth Engine Code Editor](https://code.earthengine.google.com/) and place the exported `Chennai_Sentinel2_L2A_Median_10m.tif` in `data/satellite/`.

### 3. Run the End-to-End Pipeline

```bash
python main.py
```

### 4. Run Tests & Scientific Audit

```bash
pytest -v tests/
python scripts/validate_final_project.py
```

---

## 📄 Deliverables & Reports

- **Interactive Notebook:** [`notebooks/P5_Complete_Analysis.ipynb`](notebooks/P5_Complete_Analysis.ipynb)
- **Technical Report:** [`reports/corrected_project_report.pdf`](reports/corrected_project_report.pdf) | [`reports/corrected_project_report.docx`](reports/corrected_project_report.docx)
- **Presentation Deck:** [`presentation/corrected_project_presentation.pptx`](presentation/corrected_project_presentation.pptx) (14 slides)
- **Quality Control Audit:** [`audit/FINAL_QUALITY_CONTROL_REPORT.md`](audit/FINAL_QUALITY_CONTROL_REPORT.md) (20/20 checks passed)

---

## ⚠️ Limitations & Notes

- **Temporal Reference Mismatch:** Reference strata are derived from **ESA WorldCover 10 m v200 (2021)**, whereas Sentinel-2 imagery spans **Jan–Mar 2025**. Reported accuracy metrics reflect agreement with spatially held-out 2021 WorldCover-derived samples rather than contemporaneous field ground truth.
- **SWIR Resampling:** Sentinel-2 bands `B11` and `B12` have a native `20 m` resolution and are bilinearly resampled to `10 m` to align with the VNIR grid.
