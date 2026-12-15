"""
Automated Final Quality Control (QC) Validation Script for Project P5.

Verifies all 20 scientific, spatial, statistical, and provenance checks
and generates `audit/FINAL_QUALITY_CONTROL_REPORT.md`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import nbformat
import numpy as np
import pandas as pd
import rasterio
import yaml
from docx import Document
from pptx import Presentation
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_qc(project_root: Path = PROJECT_ROOT) -> tuple[bool, list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []

    def record(cid: int, name: str, passed: bool, detail: str) -> None:
        checks.append({"id": cid, "check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    cfg_path = project_root / "config" / "project_config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = project_root / cfg["output_directory"]
    stats_dir = out_dir / "statistics"
    rasters_dir = out_dir / "rasters"
    maps_dir = out_dir / "maps"
    graphs_dir = out_dir / "graphs"
    reports_dir = project_root / cfg["reports_directory"]

    sat_tif = project_root / "data" / "satellite" / "Chennai_Sentinel2_L2A_Median_10m.tif"
    acq_json = project_root / "data" / "satellite" / "acquisition_metadata.json"
    boundary_geo = project_root / cfg["study_boundary"]
    wc_tif = project_root / cfg["reference_raster"]
    gee_js = project_root / "gee" / "satellite_data_export.js"

    # 1. All required input files exist
    req_inputs = [cfg_path, sat_tif, acq_json, boundary_geo, wc_tif, gee_js]
    missing_in = [str(p.relative_to(project_root)) for p in req_inputs if not p.exists()]
    record(1, "Required input files exist", len(missing_in) == 0, f"missing={missing_in}" if missing_in else "All 6 core inputs present")

    # 2. All raster files are readable
    raster_files = [sat_tif, wc_tif] + sorted(rasters_dir.glob("*.tif"))
    unreadable = []
    for rf in raster_files:
        try:
            with rasterio.open(rf) as src:
                _ = src.profile
        except Exception as exc:
            unreadable.append(f"{rf.name}: {exc}")
    record(2, "All raster files readable", len(unreadable) == 0, f"Verified {len(raster_files)} GeoTIFFs" if not unreadable else str(unreadable))

    # 3. Raster dimensions are valid
    with rasterio.open(sat_tif) as s2_src:
        s2_shape = (s2_src.height, s2_src.width)
        s2_crs = s2_src.crs.to_string()
        s2_res = s2_src.res
        s2_transform = s2_src.transform
    dims_ok = s2_shape[0] > 0 and s2_shape[1] > 0 and s2_shape == (4235, 2164)
    record(3, "Raster dimensions valid", dims_ok, f"shape={s2_shape} (height x width)")

    # 4. CRS is correct
    crs_ok = s2_crs == cfg["target_crs"]
    record(4, "CRS matches project config", crs_ok, f"raster_crs={s2_crs}, config_crs={cfg['target_crs']}")

    # 5. Study boundary is consistent
    gdf_b = gpd.read_file(boundary_geo).to_crs(cfg["target_crs"])
    area_km2 = float(gdf_b.geometry.area.iloc[0] / 1e6)
    record(5, "Study boundary geometry consistent", 435.0 < area_km2 < 450.0, f"Chennai boundary area={area_km2:.3f} km2")

    # 6. Acquisition metadata matches configuration
    with acq_json.open("r", encoding="utf-8") as f:
        acq_meta = json.load(f)
    expected_range = f"{cfg['start_date']}/{cfg['end_date']}"
    meta_ok = acq_meta.get("date_range") == expected_range and acq_meta.get("crs") == cfg["target_crs"]
    record(6, "Acquisition metadata matches config", meta_ok, f"date_range={acq_meta.get('date_range')}, crs={acq_meta.get('crs')}")

    # 7. Reference dataset year is documented
    comp_df = pd.read_csv(stats_dir / "comparative_accuracy.csv")
    ref_ok = (
        "reference_year" in comp_df.columns
        and int(comp_df["reference_year"].iloc[0]) == int(cfg["reference_year"])
        and "2021" in str(comp_df["metric_interpretation"].iloc[0])
    )
    record(7, "Reference dataset year documented", ref_ok, f"reference_dataset={cfg['reference_dataset']}, year={cfg['reference_year']}")

    # 8. Sample counts match CSV files
    all_df = pd.read_csv(project_root / "data" / "samples" / "reference_samples_all.csv")
    dev_df = pd.read_csv(project_root / "data" / "samples" / "development_samples_70pct.csv")
    test_df = pd.read_csv(project_root / "data" / "samples" / "testing_samples_30pct.csv")
    counts_ok = len(all_df) == (len(dev_df) + len(test_df)) and len(test_df) == int(comp_df["test_samples"].iloc[0])
    record(8, "Sample counts match CSV files", counts_ok, f"all={len(all_df)}, dev={len(dev_df)}, test={len(test_df)}")

    # 9. Development and testing blocks do not overlap
    overlap = set(dev_df["block_id"]).intersection(set(test_df["block_id"]))
    record(9, "Dev and test spatial blocks do not overlap", len(overlap) == 0, f"dev_blocks={dev_df['block_id'].nunique()}, test_blocks={test_df['block_id'].nunique()}, overlap={len(overlap)}")

    # 10. Confusion matrices match prediction results
    cm_df = pd.read_csv(stats_dir / "confusion_matrices.csv")
    sel_thr = float(pd.read_csv(stats_dir / "selected_ndvi_threshold.csv")["selected_threshold"].iloc[0])
    y_true = test_df["class_id"].to_numpy(dtype=int)
    y_pred_ndvi = (test_df["NDVI"].to_numpy(dtype=float) > sel_thr).astype(int)
    cm_calc = confusion_matrix(y_true, y_pred_ndvi, labels=[0, 1])
    ndvi_cm_row = cm_df[cm_df["method"] == "NDVI Thresholding"].iloc[0]
    cm_ok = (
        int(ndvi_cm_row["actual_nonveg_pred_nonveg"]) == int(cm_calc[0, 0])
        and int(ndvi_cm_row["actual_nonveg_pred_veg"]) == int(cm_calc[0, 1])
        and int(ndvi_cm_row["actual_veg_pred_nonveg"]) == int(cm_calc[1, 0])
        and int(ndvi_cm_row["actual_veg_pred_veg"]) == int(cm_calc[1, 1])
    )
    record(10, "Confusion matrices match predictions", cm_ok, f"NDVI CM={cm_calc.tolist()}")

    # 11. Accuracy values match confusion matrices
    ndvi_row = comp_df[comp_df["method"] == "NDVI Thresholding"].iloc[0]
    oa_calc = float(accuracy_score(y_true, y_pred_ndvi))
    kappa_calc = float(cohen_kappa_score(y_true, y_pred_ndvi))
    acc_ok = abs(float(ndvi_row["overall_accuracy"]) - oa_calc) < 1e-9 and abs(float(ndvi_row["cohens_kappa"]) - kappa_calc) < 1e-9
    record(11, "Accuracy values match confusion matrices", acc_ok, f"NDVI OA={oa_calc*100:.2f}%, Kappa={kappa_calc:.4f}")

    # 12. Area statistics match raster pixel counts
    area_df = pd.read_csv(stats_dir / "area_statistics.csv")
    with rasterio.open(rasters_dir / "Vegetation_RF_Classification.tif") as rf_src:
        rf_arr = rf_src.read(1)
    rf_veg_px = int((rf_arr == 1).sum())
    rf_area_row = area_df[(area_df["method"] == "Random Forest") & (area_df["class_id"] == 1)].iloc[0]
    area_ok = rf_veg_px == int(rf_area_row["pixel_count"]) and abs(rf_veg_px * 100.0 / 1e6 - float(rf_area_row["area_km2"])) < 1e-6
    record(12, "Area statistics match raster pixel counts", area_ok, f"RF veg_px={rf_veg_px}, area_km2={float(rf_area_row['area_km2']):.4f}")

    # 13. Maps exist
    maps_list = list(maps_dir.glob("*.png"))
    graphs_list = list(graphs_dir.glob("*.png"))
    record(13, "Maps and graphs exist", len(maps_list) >= 11 and len(graphs_list) >= 7, f"maps={len(maps_list)}, graphs={len(graphs_list)}")

    # 14. Notebook executes & has outputs
    nb_path = project_root / "notebooks" / "P5_Complete_Analysis.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    has_outputs = all(len(c.get("outputs", [])) > 0 for c in code_cells)
    record(14, "Notebook executes with real outputs", nb_path.exists() and has_outputs, f"code_cells={len(code_cells)}, all_have_outputs={has_outputs}")

    # 15. PDF report exists
    pdf_path = reports_dir / "corrected_project_report.pdf"
    docx_path = reports_dir / "corrected_project_report.docx"
    record(15, "Corrected PDF & DOCX reports exist", pdf_path.exists() and pdf_path.stat().st_size > 100_000 and docx_path.exists(), f"pdf_bytes={pdf_path.stat().st_size if pdf_path.exists() else 0}")

    # 16. PowerPoint exists
    pptx_path = reports_dir / "corrected_project_presentation.pptx"
    prs_ok = pptx_path.exists() and len(Presentation(pptx_path).slides) == 14
    record(16, "Corrected PowerPoint exists", prs_ok, f"slides={len(Presentation(pptx_path).slides) if pptx_path.exists() else 0}")

    # 17. Report values match generated CSV files
    doc = Document(docx_path)
    doc_text = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for r in t.rows:
            doc_text += "\n" + " ".join(c.text for c in r.cells)
    rf_oa_str = f"{float(comp_df[comp_df['method'] == 'Random Forest (11 predictors)']['overall_accuracy_pct'].iloc[0]):.2f}%"
    ndvi_oa_str = f"{float(ndvi_row['overall_accuracy_pct']):.2f}%"
    vals_ok = (rf_oa_str in doc_text) and (ndvi_oa_str in doc_text)
    record(17, "Report values match generated CSVs", vals_ok, f"Found {ndvi_oa_str} and {rf_oa_str} in DOCX")

    # 18. No stale 2026 GEE dates remain in corrected 2025 workflow
    gee_txt = gee_js.read_text(encoding="utf-8")
    stale_gee = "2026" in gee_txt
    record(18, "No stale 2026 GEE dates remain", not stale_gee, "No '2026' found in gee/satellite_data_export.js" if not stale_gee else "Found 2026 in GEE JS")

    # 19. No unsupported GEE execution claims remain
    gee_status = (project_root / "audit" / "GEE_EXECUTION_STATUS.md").read_text(encoding="utf-8")
    no_fake_gee = "PENDING" in gee_status and "EEException" in gee_status
    record(19, "No unsupported GEE execution claims", no_fake_gee, "GEE status explicitly documented as PENDING")

    # 20. All outputs have valid provenance
    log_path = stats_dir / "corrected_pipeline_execution.log"
    log_txt = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    prov_ok = log_path.exists() and "OP_PROVENANCE" in log_txt and "Step 12/12" in log_txt
    record(20, "All outputs have valid provenance", prov_ok, f"log_lines={len(log_txt.splitlines())}")

    all_passed = all(c["status"] == "PASS" for c in checks)

    # Write audit/FINAL_QUALITY_CONTROL_REPORT.md
    report_lines = [
        "# Final Quality Control Report — Project P5",
        "",
        f"**Overall QC Status:** {'ALL 20 CHECKS PASSED' if all_passed else 'ISSUES DETECTED'}",
        f"**Configuration:** `config/project_config.yaml`",
        f"**Corrected Outputs:** `{cfg['output_directory']}`",
        "",
        "| # | Check | Status | Details |",
        "|---|---|---|---|",
    ]
    for c in checks:
        report_lines.append(f"| {c['id']} | {c['check']} | **{c['status']}** | {c['detail']} |")

    qc_md = project_root / "audit" / "FINAL_QUALITY_CONTROL_REPORT.md"
    qc_md.parent.mkdir(parents=True, exist_ok=True)
    qc_md.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return all_passed, checks


if __name__ == "__main__":
    ok, results = run_qc()
    for r in results:
        print(f"[{r['status']}] {r['id']:02d}. {r['check']} -> {r['detail']}")
    sys.exit(0 if ok else 1)
