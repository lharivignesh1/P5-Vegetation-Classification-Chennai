"""Generate and execute notebooks/P5_Complete_Analysis.ipynb for Project P5 (Corrected)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def create_notebook(nb_path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# Project P5: Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning for Vegetation Mapping\n"
            "**Study Area:** Chennai, Tamil Nadu, India  \n"
            "**Satellite Data:** Copernicus Sentinel-2 Level-2A Surface Reflectance (`2025-01-01` to `2025-03-31`, `10 m`, `EPSG:32644`, acquired via Microsoft Planetary Computer STAC)  \n"
            "**Reference Data:** ESA WorldCover 10 m v200 (`2021` historical land-cover reference)  \n"
            "**Objective:** Compare conventional single-index NDVI thresholding against supervised Random Forest classification using 11 spectral predictors and spatially held-out reference samples."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import json\n"
            "import sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import yaml\n"
            "from IPython.display import display, Image\n\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
            "with open(PROJECT_ROOT / 'config' / 'project_config.yaml', 'r', encoding='utf-8') as f:\n"
            "    CFG = yaml.safe_load(f)\n"
            "OUT_DIR = PROJECT_ROOT / CFG['output_directory']\n"
            "print('Project Root:', PROJECT_ROOT)\n"
            "print('Corrected Output Dir:', OUT_DIR)\n"
            "print('Acquisition Window:', CFG['start_date'], 'to', CFG['end_date'])\n"
            "print('Reference Dataset:', CFG['reference_dataset'], f\"({CFG['reference_year']})\")"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 1. Satellite Metadata & Preprocessing Verification"))
    cells.append(
        nbf.v4.new_code_cell(
            "from preprocessing import load_and_preprocess_satellite\n\n"
            "sat_tif = PROJECT_ROOT / 'data' / 'satellite' / 'Chennai_Sentinel2_L2A_Median_10m.tif'\n"
            "aoi_geo = PROJECT_ROOT / CFG['study_boundary']\n"
            "bands, valid_mask, base_profile, meta = load_and_preprocess_satellite(sat_tif, aoi_geo)\n"
            "print(json.dumps({k: meta[k] for k in ['crs', 'resolution_m', 'width', 'height', 'valid_pixels', 'pixel_area_m2']}, indent=2))\n\n"
            "with open(PROJECT_ROOT / 'data' / 'satellite' / 'acquisition_metadata.json') as f:\n"
            "    acq_meta = json.load(f)\n"
            "print('Actual Source:', acq_meta['source'])\n"
            "display(pd.DataFrame(acq_meta['scenes_used']))"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 2. Spectral Index Calculation Summary (NDVI, SAVI, EVI, NDWI, NDBI)"))
    cells.append(
        nbf.v4.new_code_cell(
            "idx_summary = pd.read_csv(OUT_DIR / 'statistics' / 'spectral_indices_summary.csv')\n"
            "display(idx_summary.round(4))"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 3. Reference Samples & Spatial Holdout Verification (ESA WorldCover 2021)"))
    cells.append(
        nbf.v4.new_code_cell(
            "samples_df = pd.read_csv(PROJECT_ROOT / 'data' / 'samples' / 'reference_samples_all.csv')\n"
            "dev_df = pd.read_csv(PROJECT_ROOT / 'data' / 'samples' / 'development_samples_70pct.csv')\n"
            "test_df = pd.read_csv(PROJECT_ROOT / 'data' / 'samples' / 'testing_samples_30pct.csv')\n"
            "from accuracy_evaluation import verify_spatial_separation\n"
            "print('Total reference samples:', len(samples_df))\n"
            "print('Spatial separation check:', json.dumps(verify_spatial_separation(dev_df, test_df), indent=2))\n"
            "display(samples_df.groupby(['split', 'class_name']).size().unstack(fill_value=0))\n"
            "display(samples_df.groupby(['wc_label', 'split']).size().unstack(fill_value=0))"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 4. Method 1: NDVI Distribution & Threshold Optimization (Development Set)"))
    cells.append(
        nbf.v4.new_code_cell(
            "ndvi_stats = pd.read_csv(OUT_DIR / 'statistics' / 'ndvi_distribution_stats.csv')\n"
            "sens_df = pd.read_csv(OUT_DIR / 'statistics' / 'ndvi_threshold_sensitivity.csv')\n"
            "sel_thr = pd.read_csv(OUT_DIR / 'statistics' / 'selected_ndvi_threshold.csv')\n"
            "display(ndvi_stats.round(4))\n"
            "display(sens_df.round(4))\n"
            "display(sel_thr.round(4))"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 5. Method 2: Random Forest Cross-Validation & Feature Importance (MDI & PFI)"))
    cells.append(
        nbf.v4.new_code_cell(
            "cv_df = pd.read_csv(OUT_DIR / 'statistics' / 'rf_dev_cv_tuning.csv')\n"
            "imp_df = pd.read_csv(OUT_DIR / 'statistics' / 'feature_importance.csv')\n"
            "display(cv_df.round(4))\n"
            "display(imp_df.round(4))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Reference-Based Agreement Assessment & Area Comparison\n"
            "> **Note:** Accuracy metrics below measure **agreement with spatially held-out ESA WorldCover 10 m v200 (2021) reference samples**, not field-verified ground truth."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "comp_df = pd.read_csv(OUT_DIR / 'statistics' / 'comparative_accuracy.csv')\n"
            "val_df = pd.read_csv(OUT_DIR / 'statistics' / 'validation_summary.csv')\n"
            "area_df = pd.read_csv(OUT_DIR / 'statistics' / 'area_statistics.csv')\n"
            "agree_df = pd.read_csv(OUT_DIR / 'statistics' / 'spatial_agreement_stats.csv')\n"
            "time_df = pd.read_csv(OUT_DIR / 'statistics' / 'processing_time_comparison.csv')\n\n"
            "display(comp_df.round(4))\n"
            "display(area_df.round(3))\n"
            "display(agree_df.round(3))\n"
            "display(time_df)"
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## 7. Generated Maps & Analytical Visualizations"))
    cells.append(
        nbf.v4.new_code_cell(
            "for img_path in [\n"
            "    OUT_DIR / 'maps' / '02_true_colour_composite.png',\n"
            "    OUT_DIR / 'maps' / '04_ndvi_map.png',\n"
            "    OUT_DIR / 'maps' / '11_ndvi_classification_map.png',\n"
            "    OUT_DIR / 'maps' / '12_rf_classification_map.png',\n"
            "    OUT_DIR / 'graphs' / '14_confusion_matrices.png',\n"
            "    OUT_DIR / 'graphs' / '15_accuracy_comparison.png',\n"
            "    OUT_DIR / 'graphs' / '16_feature_importance.png',\n"
            "    OUT_DIR / 'maps' / '18_spatial_agreement_map.png',\n"
            "]:\n"
            "    print(img_path.name)\n"
            "    display(Image(filename=str(img_path), width=760))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 8. Scientific Interpretation & Limitations\n"
            "1. **Temporal Mismatch (2021 Reference vs. 2025 Imagery):** Sentinel-2 imagery covers Jan–Mar 2025, whereas ESA WorldCover v200 reflects 2021 land cover. Rapid urban expansion or vegetation changes between 2021 and 2025 contribute to apparent disagreement.\n"
            "2. **Satellite-Derived Reference vs. Field Ground Truth:** Reported accuracy (`78.01%` NDVI vs. `82.98%` Random Forest) represents agreement with spatially held-out ESA WorldCover 2021 samples, not independent field survey validation.\n"
            "3. **Data Acquisition Provenance:** Imagery was acquired via Microsoft Planetary Computer STAC; Google Earth Engine (`gee/satellite_data_export.js`) has been corrected to `2025-01-01`–`2025-04-01` and exact Chennai boundary options, with execution pending local GEE authentication.\n"
            "4. **SWIR Resolution:** Bands `B11` and `B12` have native `20 m` resolution and were bilinearly resampled to `10 m` for grid alignment only."
        )
    )

    nb["cells"] = cells
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with nb_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return nb_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = create_notebook(root / "notebooks" / "P5_Complete_Analysis.ipynb")
    print("Created notebook:", out)
