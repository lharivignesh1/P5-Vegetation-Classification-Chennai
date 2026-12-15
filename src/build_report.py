"""
Generate the final academic Project Report (DOCX and PDF) for Project P5.

Reads actual quantitative results, scene metadata, area statistics, accuracy metrics,
feature importances, and generated figures directly from the executed pipeline outputs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

NAVY = RGBColor(15, 41, 66)
FOREST = RGBColor(20, 83, 45)
DARK_TEXT = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_table_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders)


def _add_page_number_field(run: Any) -> None:
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = NAVY
    # Bottom accent border under H1
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="14532D"/></w:pBdr>')
    p_pr.append(p_bdr)


def _add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = FOREST


def _add_para(doc: Document, text: str, bold_prefix: str | None = None, space_after: int = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK_TEXT


def _add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    rb = p.add_run(bold_prefix)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10.2)
    rb.font.bold = True
    rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = DARK_TEXT


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Expected figure not found: {img_path}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    cr = cp.add_run(caption)
    cr.font.name = "Calibri"
    cr.font.size = Pt(9.2)
    cr.font.italic = True
    cr.font.color.rgb = MUTED


def _add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str | None = None) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        cr.font.name = "Calibri"
        cr.font.size = Pt(9.5)
        cr.font.bold = True
        cr.font.color.rgb = NAVY

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        _set_cell_shading(cell, "0F2942")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(9.2)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
    # Repeat header row across page breaks
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

    for i, row in enumerate(rows):
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            _set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.0)
            r.font.color.rgb = DARK_TEXT

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _export_docx_to_pdf_word(docx_path: Path, pdf_path: Path) -> None:
    """Convert DOCX to PDF using installed Microsoft Word COM automation."""
    ps_script = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "$word.DisplayAlerts = 0; "
        f"$doc = $word.Documents.Open('{str(docx_path.resolve())}'); "
        "$doc.Fields.Update() | Out-Null; "
        f"$doc.SaveAs([ref]'{str(pdf_path.resolve())}', [ref]17); "
        "$doc.Close([ref]$false); "
        "$word.Quit()"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Word DOCX->PDF conversion failed: {res.stderr or res.stdout}")


def build_report(project_root: Path) -> tuple[Path, Path]:
    stats_dir = project_root / "outputs" / "corrected" / "statistics"
    maps_dir = project_root / "outputs" / "corrected" / "maps"
    graphs_dir = project_root / "outputs" / "corrected" / "graphs"
    samples_dir = project_root / "data" / "samples"
    sat_dir = project_root / "data" / "satellite"
    report_dir = project_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # Load actual computed outputs
    with (sat_dir / "acquisition_metadata.json").open("r", encoding="utf-8") as f:
        acq_meta = json.load(f)
    with (stats_dir / "raster_metadata.json").open("r", encoding="utf-8") as f:
        raster_meta = json.load(f)

    idx_df = pd.read_csv(stats_dir / "spectral_indices_summary.csv")
    ndvi_dist = pd.read_csv(stats_dir / "ndvi_distribution_stats.csv").iloc[0]
    sens_df = pd.read_csv(stats_dir / "ndvi_threshold_sensitivity.csv")
    sel_thr_row = pd.read_csv(stats_dir / "selected_ndvi_threshold.csv").iloc[0]
    cv_df = pd.read_csv(stats_dir / "rf_dev_cv_tuning.csv")
    imp_df = pd.read_csv(stats_dir / "feature_importance.csv")
    comp_df = pd.read_csv(stats_dir / "comparative_accuracy.csv")
    rep_df = pd.read_csv(stats_dir / "classification_reports.csv")
    area_df = pd.read_csv(stats_dir / "area_statistics.csv")
    agree_df = pd.read_csv(stats_dir / "spatial_agreement_stats.csv")
    time_df = pd.read_csv(stats_dir / "processing_time_comparison.csv")
    samples_df = pd.read_csv(samples_dir / "reference_samples_all.csv")

    sel_thr = float(sel_thr_row["selected_threshold"])
    ndvi_row = comp_df[comp_df["method"] == "NDVI Thresholding"].iloc[0]
    rf_row = comp_df[comp_df["method"] == "Random Forest (11 predictors)"].iloc[0]
    rf_ndvi_row = comp_df[comp_df["method"] == "Random Forest (NDVI only)"].iloc[0]

    ndvi_veg_area = area_df[(area_df["method"] == "NDVI Thresholding") & (area_df["class_id"] == 1)].iloc[0]
    rf_veg_area = area_df[(area_df["method"] == "Random Forest") & (area_df["class_id"] == 1)].iloc[0]
    total_km2 = float(ndvi_veg_area["total_study_area_km2"])
    total_ha = float(ndvi_veg_area["total_study_area_ha"])
    delta_oa = float(rf_row["overall_accuracy_pct"] - ndvi_row["overall_accuracy_pct"])
    delta_kappa = float(rf_row["cohens_kappa"] - ndvi_row["cohens_kappa"])
    total_agree_pct = float(agree_df[agree_df["code"].isin([0, 1])]["percentage"].sum())

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.90)
        section.right_margin = Inches(0.90)
        section.different_first_page_header_footer = True

        hdr = section.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("Project P5 — Comparative NDVI Thresholding vs. Random Forest Vegetation Mapping (Chennai)")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED

        ftr = section.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = ftr.add_run("India Space Academy | Department of Space Education   |   Page ")
        fr1.font.name = "Calibri"
        fr1.font.size = Pt(8.5)
        fr1.font.color.rgb = MUTED
        fr_pg = ftr.add_run()
        fr_pg.font.name = "Calibri"
        fr_pg.font.size = Pt(8.5)
        fr_pg.font.color.rgb = MUTED
        _add_page_number_field(fr_pg)

    # =========================================================================
    # 1. COVER PAGE (Academy Format + P5 Specifications)
    # =========================================================================
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(18)
    r_inst = p_top.add_run("INDIA SPACE ACADEMY\nDepartment of Space Education")
    r_inst.font.name = "Calibri"
    r_inst.font.size = Pt(16)
    r_inst.font.bold = True
    r_inst.font.color.rgb = NAVY

    p_prog = doc.add_paragraph()
    p_prog.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_prog.paragraph_format.space_before = Pt(8)
    p_prog.paragraph_format.space_after = Pt(24)
    r_prog = p_prog.add_run(
        "Internship Programme: “From Satellite Data to Machine Learning:\n"
        "Remote Sensing and Geospatial Analysis Using Python”"
    )
    r_prog.font.name = "Calibri"
    r_prog.font.size = Pt(11.5)
    r_prog.font.italic = True
    r_prog.font.color.rgb = FOREST

    p_code = doc.add_paragraph()
    p_code.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_code.paragraph_format.space_before = Pt(18)
    p_code.paragraph_format.space_after = Pt(8)
    r_code = p_code.add_run("PROJECT REPORT — PROJECT CODE: P5")
    r_code.font.name = "Calibri"
    r_code.font.size = Pt(13)
    r_code.font.bold = True
    r_code.font.color.rgb = FOREST

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(16)
    r_title = p_title.add_run(
        "Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning "
        "for Vegetation Mapping Using Sentinel-2 Satellite Imagery and Geospatial Analysis"
    )
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(18.5)
    r_title.font.bold = True
    r_title.font.color.rgb = NAVY

    p_loc = doc.add_paragraph()
    p_loc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_loc.paragraph_format.space_after = Pt(34)
    r_loc = p_loc.add_run("Study Area: Chennai, Tamil Nadu, India")
    r_loc.font.name = "Calibri"
    r_loc.font.size = Pt(13)
    r_loc.font.bold = True
    r_loc.font.color.rgb = DARK_TEXT

    _add_table(
        doc,
        ["Submission Field", "Project Details"],
        [
            ["Project Code & Title", "P5 — Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning for Vegetation Mapping"],
            ["Name of the Participant", "[Participant Name — Update Prior to LMS Portal Upload]"],
            ["Designation & Institution", "Remote Sensing & Machine Learning Intern, India Space Academy"],
            ["Course Coordinator", "Dr. Alisha Sinha (Department of Space Education)"],
            ["Study Area & CRS", f"Chennai, Tamil Nadu, India ({raster_meta['crs']}, {raster_meta['resolution_m'][0]:.0f} m grid)"],
            ["Date of Submission", "December 2026"],
        ],
    )
    doc.add_page_break()

    # =========================================================================
    # 2. ABSTRACT
    # =========================================================================
    _add_heading_1(doc, "Abstract")
    _add_para(
        doc,
        f"Accurate urban and peri-urban vegetation mapping is essential for ecological conservation, urban heat mitigation, "
        f"and sustainable municipal planning. This study presents an empirical comparison between conventional single-index "
        f"Normalized Difference Vegetation Index (NDVI) thresholding and supervised Random Forest (RF) machine learning for "
        f"binary vegetation and non-vegetation classification over Chennai, Tamil Nadu, India ({total_km2:.2f} km²). Using "
        f"cloud- and shadow-masked Copernicus Sentinel-2 Level-2A Surface Reflectance imagery acquired during the clear "
        f"post-monsoon season ({acq_meta['date_range']}, {len(acq_meta['scenes_used'])} scenes across MGRS tiles 44PLV and 44PMV) "
        f"harmonized to a common 10 m UTM Zone 44N grid ({raster_meta['valid_pixels']:,} valid pixels), six multispectral bands "
        f"(B2, B3, B4, B8, B11, B12) and five spectral indices (NDVI, SAVI with L=0.5, EVI, NDWI, and NDBI) were computed. "
        f"To ensure unbiased comparison free from threshold circularity and spatial leakage, {len(samples_df)} independent "
        f"reference observations stratified across ESA WorldCover 10 m (v200) land-cover classes were partitioned via 2 km × 2 km "
        f"spatial blocks into a 70% development set (n = {len(samples_df[samples_df['split'] == 'dev'])}) and a 30% independent "
        f"testing set (n = {len(samples_df[samples_df['split'] == 'test'])}). Development-set sensitivity analysis (0.10–0.40) "
        f"selected an optimal NDVI threshold of {sel_thr:.2f}. On the independent testing set, Random Forest (11 predictors) achieved "
        f"an overall accuracy of {rf_row['overall_accuracy_pct']:.2f}% (Vegetation F1 = {rf_row['vegetation_f1']:.3f}, "
        f"Balanced Accuracy = {rf_row['balanced_accuracy']:.3f}, Cohen's κ = {rf_row['cohens_kappa']:.3f}), outperforming NDVI "
        f"thresholding ({ndvi_row['overall_accuracy_pct']:.2f}% overall accuracy, Vegetation F1 = {ndvi_row['vegetation_f1']:.3f}, "
        f"κ = {ndvi_row['cohens_kappa']:.3f}) by {delta_oa:+.2f} percentage points (Δκ = {delta_kappa:+.3f}). Both maps showed "
        f"{total_agree_pct:.2f}% spatial agreement, estimating Chennai vegetation coverage at {ndvi_veg_area['area_km2']:.2f} km² "
        f"({ndvi_veg_area['percentage']:.2f}%) under NDVI thresholding and {rf_veg_area['area_km2']:.2f} km² "
        f"({rf_veg_area['percentage']:.2f}%) under Random Forest. Feature importance analysis confirms that combining soil-adjusted, "
        f"water-sensitive, and SWIR predictors resolves spectral confusion in sparse urban greenery, bare soil, and coastal water "
        f"that limits single-threshold methods."
    )
    doc.add_page_break()

    # =========================================================================
    # 3. TABLE OF CONTENTS
    # =========================================================================
    _add_heading_1(doc, "Table of Contents")
    toc_items = [
        ("Abstract", "2"),
        ("1. Introduction & Project Title", "4"),
        ("2. Project Objectives", "4"),
        ("3. Study Area — Chennai, Tamil Nadu, India", "4"),
        ("4. Data Sources & Satellite Imagery Inventory", "5"),
        ("5. Methodology (GEE, Python & GIS Workflows)", "7"),
        ("6. Satellite Image Preprocessing", "8"),
        ("7. Spectral Index Calculation", "10"),
        ("8. Method 1: NDVI Threshold Classification", "16"),
        ("9. Method 2: Random Forest Classification & Feature Importance", "19"),
        ("10. Accuracy Assessment", "22"),
        ("11. Comparative Analysis & Area Statistics", "24"),
        ("12. Results and Discussion", "26"),
        ("13. Limitations", "27"),
        ("14. Conclusion", "27"),
        ("15. References", "27"),
    ]
    _add_table(doc, ["Section", "Page"], [[s, f"Page {p}"] for s, p in toc_items])
    doc.add_page_break()

    # =========================================================================
    # 4. INTRODUCTION
    # =========================================================================
    _add_heading_1(doc, "1. Introduction")
    _add_para(
        doc,
        "Comparative Assessment of NDVI Thresholding and Random Forest Machine Learning for Vegetation Mapping Using "
        "Sentinel-2 Satellite Imagery and Geospatial Analysis.",
        bold_prefix="Project Title (P5): ",
    )
    _add_para(
        doc,
        "Urban and peri-urban vegetation regulates microclimate, mitigates surface urban heat islands, supports urban "
        "biodiversity, and buffers stormwater runoff. Rapid coastal urbanization across Indian metropolitan regions has "
        "intensified fragmentation between green corridors, wetlands, scrubland, and dense impervious infrastructure, creating "
        "a strong demand for repeatable, high-resolution (10 m) vegetation monitoring workflows."
    )
    _add_para(
        doc,
        "Traditionally, satellite vegetation mapping relies on thresholding the Normalized Difference Vegetation Index (NDVI), "
        "often adopting heuristic cutoffs such as NDVI > 0.20. While computationally lightweight and physically intuitive, "
        "single-index thresholding projects complex multispectral reflectance onto a single two-band ratio (Red and NIR), leaving "
        "classifications vulnerable to soil background reflectance in sparse canopies, NIR saturation in dense forests, and spectral "
        "confusion across turbid coastal water, dark urban shadows, and dry scrub. Conversely, supervised ensemble algorithms such as "
        "Random Forest (RF) integrate multiple raw optical/SWIR bands alongside vegetation, soil-adjusted, moisture, and built-up "
        "indices to learn nonlinear decision boundaries across heterogeneous landscapes."
    )
    _add_para(
        doc,
        "This study rigorously benchmarks calibrated NDVI thresholding against an 11-predictor Random Forest classifier over "
        "Chennai, Tamil Nadu using Sentinel-2 Level-2A Surface Reflectance imagery, an independent ESA WorldCover 10 m reference "
        "sample design with spatial block separation, and identical independent validation protocols."
    )

    # =========================================================================
    # 5. PROJECT OBJECTIVES
    # =========================================================================
    _add_heading_1(doc, "2. Project Objectives")
    _add_bullet(doc, "Satellite Acquisition & Harmonization: ", "Acquire and preprocess multi-scene Sentinel-2 Level-2A Surface Reflectance imagery for Chennai during a cloud-free post-monsoon period on an aligned 10 m UTM Zone 44N grid.")
    _add_bullet(doc, "Multispectral Index Engineering: ", "Compute five complementary spectral indices (NDVI, SAVI with L=0.5, EVI, NDWI, and NDBI) with rigorous zero-denominator and NoData masking.")
    _add_bullet(doc, "Calibrated NDVI Thresholding: ", "Analyze Chennai's NDVI distribution and systematically evaluate candidate thresholds (0.10–0.40) on a 70% development dataset before mapping vegetation.")
    _add_bullet(doc, "Supervised Random Forest Modelling: ", "Train an 11-predictor Random Forest classifier using spatially separated independent reference samples and quantify predictor contributions via MDI and PFI.")
    _add_bullet(doc, "Independent Comparative Assessment: ", "Evaluate both methods on identical 30% independent testing samples using Confusion Matrices, Overall Accuracy, Precision, Recall, F1-score, Balanced Accuracy, Cohen's Kappa, runtime, area (m², ha, km²), spatial agreement mapping, and GIS vectorization.")

    # =========================================================================
    # 6. STUDY AREA
    # =========================================================================
    _add_heading_1(doc, "3. Study Area")
    _add_para(
        doc,
        f"The study area comprises Chennai District (Greater Chennai administrative boundary), Tamil Nadu, located along the "
        f"Coromandel Coast of southeastern India (approximately 12.88°N–13.23°N, 80.12°E–80.33°E), covering {total_km2:.2f} km² "
        f"({total_ha:,.1f} ha) across {raster_meta['valid_pixels']:,} valid 10 m pixels. Chennai exhibits a tropical wet-and-dry "
        f"climate dominated by the Northeast Monsoon (October–December), which drives peak vegetative greenness and wetland "
        f"inundation into January–March."
    )
    _add_para(
        doc,
        "The urban-ecological mosaic of Chennai provides an ideal testbed for comparing vegetation classifiers: dense urban tree "
        "cover inside Guindy National Park and IIT Madras; coastal mangroves and marsh vegetation in Pallikaranai Marsh and "
        "Adyar Estuary; riparian vegetation along the Cooum River, Adyar River, and Buckingham Canal; peri-urban scrubland, "
        "grassland, and agricultural patches in northern and southern wards (Madhavaram, Ambattur, Sholinganallur); and extensive "
        "high-density residential/industrial impervious zones, coastal sand beaches, and brackish creeks (Ennore Creek)."
    )
    _add_figure(
        doc,
        maps_dir / "01_chennai_study_area_map.png",
        "Figure 1: Chennai, Tamil Nadu study area location map showing regional Tamil Nadu context and key ecological/urban landmarks.",
        width_in=6.2,
    )

    # =========================================================================
    # 7. DATA SOURCES
    # =========================================================================
    _add_heading_1(doc, "4. Data Sources")
    _add_para(
        doc,
        "All primary satellite imagery, administrative boundaries, and independent reference land-cover products were acquired from "
        "authoritative open-access archives. Because local Google Earth Engine CLI credentials were not pre-configured on the "
        "workstation, the complete GEE acquisition script (gee/satellite_data_export.js) was authored and documented alongside an "
        "automated Copernicus Sentinel-2 L2A STAC pipeline yielding the identical harmonized surface reflectance product."
    )
    _add_table(
        doc,
        ["Dataset", "Source & Collection / Product", "Source URL", "Role in P5"],
        [
            ["Sentinel-2 L2A Surface Reflectance", "COPERNICUS/S2_SR_HARMONIZED (via Microsoft Planetary Computer STAC)", "https://planetarycomputer.microsoft.com / https://dataspace.copernicus.eu", "Primary 6-band 10 m median composite (Jan–Mar 2025)"],
            ["Administrative Boundary", "OpenStreetMap Nominatim (Chennai District, Tamil Nadu)", "https://nominatim.openstreetmap.org", "AOI clipping polygon & Tamil Nadu context"],
            ["Independent Land Cover", "ESA WorldCover 10 m v200 (2021)", "https://esa-worldcover.org", "Independent stratified reference sample design (no NDVI circularity)"],
        ],
        caption="Table 1: Summary of primary satellite, boundary, and independent reference datasets.",
    )
    _add_table(
        doc,
        ["Band", "Spectral Region", "Central Wavelength (nm)", "Native Resolution", "Composite Grid"],
        [
            ["B2", "Blue", "490 nm", "10 m", "10 m (EPSG:32644)"],
            ["B3", "Green", "560 nm", "10 m", "10 m (EPSG:32644)"],
            ["B4", "Red", "665 nm", "10 m", "10 m (EPSG:32644)"],
            ["B8", "Near Infrared (NIR)", "842 nm", "10 m", "10 m (EPSG:32644)"],
            ["B11", "Shortwave Infrared 1 (SWIR-1)", "1610 nm", "20 m", "10 m (bilinear resampled)"],
            ["B12", "Shortwave Infrared 2 (SWIR-2)", "2190 nm", "20 m", "10 m (bilinear resampled)"],
        ],
        caption="Table 2: Sentinel-2 Level-2A spectral bands utilized in this study.",
    )
    scene_rows = []
    for sc in acq_meta["scenes_used"]:
        scene_rows.append(
            [
                sc["id"],
                sc["datetime"][:10] if sc["datetime"] else "",
                sc["mgrs_tile"],
                f"{sc['cloud_cover_pct']:.2f}%",
                sc["processing_baseline"],
                f"{sc['valid_aoi_pixels']:,}",
            ]
        )
    _add_table(
        doc,
        ["Sentinel-2 Scene ID", "Date", "MGRS Tile", "Scene Cloud %", "Baseline", "Valid AOI Pixels"],
        scene_rows,
        caption=f"Table 3: Actual Sentinel-2 Level-2A scenes composited for Chennai ({acq_meta['date_range']}, cloud filter < {acq_meta['max_cloud_cover_filter_pct']}%).",
    )

    # =========================================================================
    # 8. METHODOLOGY
    # =========================================================================
    _add_heading_1(doc, "5. Methodology")
    _add_para(
        doc,
        "Following India Space Academy Project P5 guidelines, the comparative pipeline separates platform responsibilities cleanly "
        "across Google Earth Engine (cloud screening and export specification), Python (geospatial preprocessing, spectral indices, "
        "spatial-block reference sampling, threshold optimization, Random Forest training, accuracy evaluation, area calculation, and "
        "cartography), and GIS vector workflows (GeoPackage polygon outputs inspectable in QGIS)."
    )
    _add_figure(
        doc,
        graphs_dir / "00_methodology_flowchart.png",
        "Figure 2: End-to-end comparative methodology connecting Sentinel-2 acquisition, NDVI thresholding, and Random Forest classification.",
        width_in=5.8,
    )
    _add_heading_2(doc, "5.1 Google Earth Engine (GEE) & STAC Acquisition Workflow")
    _add_bullet(doc, "Authoritative Configuration: ", "All acquisition parameters (2025-01-01 to 2025-03-31, EPSG:32644, 10 m, <20% cloud cover, 6 bands) are defined in config/project_config.yaml, which also generates gee/satellite_data_export.js.")
    _add_bullet(doc, "Actual Executed Source (Microsoft Planetary Computer STAC): ", "Because local GEE authentication was unavailable, src/data_acquisition.py acquired the 8 Copernicus Sentinel-2 L2A scenes (2025-01-01 to 2025-03-31) via Planetary Computer STAC, applied SCL cloud/shadow masking, harmonized baseline 05.11 BOA offsets, and exported the 10 m EPSG:32644 median composite.")
    _add_bullet(doc, "Google Earth Engine Script (Pending Execution): ", "gee/satellite_data_export.js uses COPERNICUS/S2_SR_HARMONIZED with START_DATE='2025-01-01', exclusive END_DATE='2025-04-01', QA60+SCL masking, and exact Chennai boundary asset options; GEE execution is marked pending until user authentication.")

    _add_heading_2(doc, "5.2 Python & GIS Processing Workflow")
    _add_bullet(doc, "Preprocessing & Raster Alignment: ", "Load GeoTIFF via Rasterio, verify CRS/resolution/bounds/NoData consistency, and derive common valid pixel mask.")
    _add_bullet(doc, "Independent Spatial-Block Sampling: ", "Sample homogeneous 3x3 patches across ESA WorldCover 10 m strata (avoiding NDVI threshold circularity) and split 70:30 by 2 km × 2 km spatial blocks.")
    _add_bullet(doc, "Dual Classification & Evaluation: ", "Optimize NDVI threshold on 70% dev samples; train 11-feature Random Forest via 5-fold GroupKFold spatial CV; benchmark both on identical 30% test blocks; vectorize outputs to GeoPackage (.gpkg) for QGIS verification.")

    # =========================================================================
    # 9. SATELLITE IMAGE PREPROCESSING
    # =========================================================================
    _add_heading_1(doc, "6. Satellite Image Preprocessing")
    _add_para(
        doc,
        f"Eight low-cloud Sentinel-2 Level-2A scenes (0.23%–4.54% scene cloud cover) spanning MGRS tiles 44PLV and 44PMV were "
        f"cloud-masked using the native 20 m Scene Classification Layer (SCL), excluding classes 0 (NoData), 1 (Saturated/Defective), "
        f"3 (Cloud Shadows), 8 (Medium Cloud Probability), 9 (High Cloud Probability), 10 (Thin Cirrus), and 11 (Snow/Ice). "
        f"Because ESA Processing Baseline {acq_meta['scenes_used'][0]['processing_baseline']} applies a +1000 digital number offset "
        f"to Bottom-of-Atmosphere (BOA) reflectance, pixel values were harmonized via ρ = (DN × 0.0001) − 0.1 and clipped to [0, 1]. "
        f"The 20 m SWIR bands (B11, B12) were bilinearly resampled onto the common 10 m EPSG:32644 grid ({raster_meta['width']} × "
        f"{raster_meta['height']} pixels); resampling aligns pixel geometry without increasing native 20 m SWIR spatial detail. "
        f"Across Chennai, {raster_meta['valid_pixels']:,} of {raster_meta['aoi_pixels']:,} AOI pixels ({acq_meta['coverage_pct']:.2f}%) "
        f"remained completely cloud-free across all six bands."
    )
    _add_figure(
        doc,
        maps_dir / "02_true_colour_composite.png",
        "Figure 3: Sentinel-2 True-Colour Composite (RGB: B4, B3, B2) of Chennai at 10 m spatial resolution.",
        width_in=5.5,
    )
    _add_figure(
        doc,
        maps_dir / "03_false_colour_composite.png",
        "Figure 4: Sentinel-2 False-Colour Composite (RGB: B8, B4, B3) highlighting healthy vegetation in red and built-up surfaces in cyan/grey.",
        width_in=5.5,
    )

    # =========================================================================
    # 10. SPECTRAL INDEX CALCULATION
    # =========================================================================
    _add_heading_1(doc, "7. Spectral Index Calculation")
    _add_para(
        doc,
        "Five spectral indices were derived from the [0, 1]-scaled surface reflectance bands. Zero or near-zero denominators "
        "(|denominator| <= 1e-6) and pixels outside the valid AOI mask were explicitly assigned IEEE NaN."
    )
    _add_bullet(doc, "NDVI = (B8 − B4) / (B8 + B4): ", "Primary greenness index contrasting NIR leaf-cell reflectance against Red chlorophyll absorption.")
    _add_bullet(doc, "SAVI = ((B8 − B4) / (B8 + B4 + L)) × (1 + L), L = 0.5: ", "Introduces soil-adjustment factor L=0.5 to suppress bright soil background noise in sparse urban/peri-urban vegetation.")
    _add_bullet(doc, "EVI = 2.5 × ((B8 − B4) / (B8 + 6×B4 − 7.5×B2 + 1)): ", "Reduces atmospheric aerosol scattering (via B2) and mitigates NDVI saturation in dense canopies such as Guindy National Park.")
    _add_bullet(doc, "NDWI = (B3 − B8) / (B3 + B8): ", "McFeeters water index isolating open water (Adyar, Cooum, Ennore Creek, lakes) from vegetated surfaces.")
    _add_bullet(doc, "NDBI = (B11 − B8) / (B11 + B8): ", "Built-up index exploiting high SWIR-1 reflectance of concrete, asphalt, and dry exposed soil.")

    idx_rows = []
    for _, r in idx_df.iterrows():
        idx_rows.append(
            [
                r["index"],
                f"{r['min']:.4f}",
                f"{r['max']:.4f}",
                f"{r['mean']:.4f}",
                f"{r['median']:.4f}",
                f"{r['std']:.4f}",
                f"[{r['p05']:.3f}, {r['p95']:.3f}]",
            ]
        )
    _add_table(
        doc,
        ["Index", "Min", "Max", "Mean", "Median", "Std. Dev.", "5th–95th Pct"],
        idx_rows,
        caption=f"Table 4: Descriptive statistics of computed spectral indices across {raster_meta['valid_pixels']:,} valid Chennai pixels.",
    )
    _add_figure(doc, maps_dir / "04_ndvi_map.png", "Figure 5: Spatial distribution of Normalized Difference Vegetation Index (NDVI) across Chennai.", width_in=5.3)
    _add_figure(doc, maps_dir / "05_savi_map.png", "Figure 6: Soil Adjusted Vegetation Index (SAVI, L = 0.5) map of Chennai.", width_in=5.3)
    _add_figure(doc, maps_dir / "06_evi_map.png", "Figure 7: Enhanced Vegetation Index (EVI) map of Chennai.", width_in=5.3)
    _add_figure(doc, maps_dir / "07_ndwi_map.png", "Figure 8: Normalized Difference Water Index (NDWI) map highlighting Chennai water bodies and coast.", width_in=5.3)
    _add_figure(doc, maps_dir / "08_ndbi_map.png", "Figure 9: Normalized Difference Built-up Index (NDBI) map highlighting dense impervious surfaces.", width_in=5.3)

    # =========================================================================
    # 11. NDVI THRESHOLD CLASSIFICATION
    # =========================================================================
    _add_heading_1(doc, "8. Method 1: NDVI Threshold Classification")
    _add_para(
        doc,
        f"Across Chennai's {int(ndvi_dist['valid_pixels']):,} valid pixels, NDVI spans {ndvi_dist['min']:.4f} to {ndvi_dist['max']:.4f} "
        f"with a mean of {ndvi_dist['mean']:.4f}, median of {ndvi_dist['median']:.4f}, and standard deviation of {ndvi_dist['std']:.4f} "
        f"(skewness = {ndvi_dist['skewness']:.3f}). This positively skewed distribution reflects Chennai's heavily urbanized matrix "
        f"(dominant low-NDVI built-up core) alongside concentrated vegetated parks, marshlands, and peri-urban corridors."
    )
    _add_figure(
        doc,
        graphs_dir / "09_ndvi_histogram.png",
        f"Figure 10: Overall Chennai NDVI pixel histogram (left) and reference sample class overlap with selected threshold {sel_thr:.2f} (right).",
        width_in=6.2,
    )
    _add_para(
        doc,
        f"Seven candidate thresholds (0.10 to 0.40 at 0.05 increments) were evaluated strictly on the development reference samples "
        f"(n = {int(sel_thr_row['dev_samples_count'])}). Raising the threshold increases vegetation precision by rejecting bare soil "
        f"and sparse built-up edges, at the expense of lower vegetation recall. Maximizing Vegetation F1-score (and Balanced Accuracy) "
        f"identified NDVI > {sel_thr:.2f} as the optimal study-area threshold (Dev F1 = {sel_thr_row['dev_vegetation_f1']:.4f}, "
        f"Dev Balanced Accuracy = {sel_thr_row['dev_balanced_accuracy']:.4f})."
    )
    sens_rows = [
        [
            f"{r['threshold']:.2f}",
            f"{r['overall_accuracy']*100:.2f}%",
            f"{r['vegetation_precision']:.4f}",
            f"{r['vegetation_recall']:.4f}",
            f"{r['vegetation_f1']:.4f}",
            f"{r['balanced_accuracy']:.4f}",
        ]
        for _, r in sens_df.iterrows()
    ]
    _add_table(
        doc,
        ["Candidate Threshold", "Dev Overall Acc.", "Veg. Precision", "Veg. Recall", "Veg. F1-Score", "Balanced Acc."],
        sens_rows,
        caption="Table 5: NDVI threshold sensitivity analysis evaluated on the 70% development reference dataset.",
    )
    _add_figure(
        doc,
        graphs_dir / "10_ndvi_threshold_sensitivity.png",
        "Figure 11: Sensitivity curve showing Precision–Recall trade-off and optimal F1 threshold selection on development data.",
        width_in=5.8,
    )
    _add_figure(
        doc,
        maps_dir / "11_ndvi_classification_map.png",
        f"Figure 12: Method 1 binary vegetation classification map using calibrated rule NDVI > {sel_thr:.2f} (NoData = 255).",
        width_in=5.4,
    )

    # =========================================================================
    # 12. RANDOM FOREST CLASSIFICATION
    # =========================================================================
    _add_heading_1(doc, "9. Method 2: Random Forest Classification")
    _add_para(
        doc,
        f"Independent reference samples were generated strictly from ESA WorldCover 10 m (v200) inside homogeneous 3×3 patches "
        f"(min spacing 80 m) to prevent boundary mixing and avoid circular dependence on NDVI. In total, {len(samples_df)} points "
        f"were collected across Tree cover, Shrubland, Grassland, Cropland, Herbaceous wetland, Mangroves (Class 1 = Vegetation, "
        f"n = {int((samples_df['class_id'] == 1).sum())}) and Built-up, Bare/sparse, Permanent water bodies (Class 0 = Non-Vegetation, "
        f"n = {int((samples_df['class_id'] == 0).sum())}). Using 2 km × 2 km spatial blocks, samples were divided into geographically "
        f"disjoint development (n = {len(samples_df[samples_df['split'] == 'dev'])}, "
        f"{100*len(samples_df[samples_df['split'] == 'dev'])/len(samples_df):.1f}%) and independent testing "
        f"(n = {len(samples_df[samples_df['split'] == 'test'])}, "
        f"{100*len(samples_df[samples_df['split'] == 'test'])/len(samples_df):.1f}%) subsets."
    )
    _add_figure(
        doc,
        maps_dir / "13_reference_samples_map.png",
        "Figure 13: Spatial distribution of ESA WorldCover reference samples partitioned by 2 km spatial blocks (70% dev / 30% test).",
        width_in=5.4,
    )
    cv_rows = [
        [
            r["config"],
            str(r["n_estimators"]),
            str(r["max_depth"]),
            str(r["min_samples_leaf"]),
            f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}",
            f"{r['cv_balanced_acc_mean']:.4f}",
        ]
        for _, r in cv_df.iterrows()
    ]
    _add_table(
        doc,
        ["Configuration", "Trees", "Max Depth", "Min Leaf", "5-Fold Spatial CV F1", "CV Balanced Acc."],
        cv_rows,
        caption="Table 6: Development-set 5-fold GroupKFold spatial cross-validation comparison for Random Forest.",
    )
    _add_figure(
        doc,
        maps_dir / "12_rf_classification_map.png",
        "Figure 14: Method 2 Random Forest supervised vegetation classification map using all 11 predictors.",
        width_in=5.4,
    )

    _add_heading_2(doc, "9.1 Feature Importance Analysis (MDI & PFI)")
    imp_rows = [
        [
            str(int(r["mdi_rank"])),
            r["feature"],
            f"{r['mdi_importance']:.4f}",
            str(int(r["pfi_rank"])),
            f"{r['pfi_importance_mean']:.4f} ± {r['pfi_importance_std']:.4f}",
        ]
        for _, r in imp_df.iterrows()
    ]
    _add_table(
        doc,
        ["MDI Rank", "Predictor", "MDI Importance", "PFI Rank", "PFI Balanced Acc. Drop (±SD)"],
        imp_rows,
        caption="Table 7: Random Forest feature importance measured by Mean Decrease in Impurity (MDI) and test-set Permutation Feature Importance (PFI).",
    )
    _add_figure(
        doc,
        graphs_dir / "16_feature_importance.png",
        "Figure 15: Predictor importance rankings showing complementary roles of vegetation indices, SWIR bands, and NDWI/NDBI.",
        width_in=6.2,
    )

    # =========================================================================
    # 13. ACCURACY ASSESSMENT
    # =========================================================================
    _add_heading_1(doc, "10. Accuracy Assessment")
    _add_para(
        doc,
        f"All classifiers were evaluated on the exact same held-out spatial-block testing dataset (n = {int(rf_row['test_samples'])}). "
        f"In addition to the two primary methods, an ablation Random Forest trained solely on NDVI was benchmarked to separate "
        f"algorithmic flexibility from multispectral feature richness."
    )
    acc_rows = [
        [
            r["method"],
            f"{r['overall_accuracy_pct']:.2f}%",
            f"{r['vegetation_precision']:.4f}",
            f"{r['vegetation_recall']:.4f}",
            f"{r['vegetation_f1']:.4f}",
            f"{r['balanced_accuracy']:.4f}",
            f"{r['cohens_kappa']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    _add_table(
        doc,
        ["Classification Method", "Overall Acc.", "Veg. User's (Prec.)", "Veg. Prod.'s (Rec.)", "Veg. F1", "Balanced Acc.", "Cohen's κ"],
        acc_rows,
        caption="Table 8: Agreement with spatially held-out ESA WorldCover 10 m v200 (2021) reference samples across NDVI Thresholding, Random Forest (11 predictors), and NDVI-only RF ablation (not field-verified ground truth).",
    )

    rep_rows = [
        [
            r["method"],
            r["label"],
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1_score']:.4f}",
            str(int(r["support"])),
        ]
        for _, r in rep_df.iterrows()
    ]
    _add_table(
        doc,
        ["Method", "Class / Summary", "Precision", "Recall", "F1-Score", "Support"],
        rep_rows,
        caption="Table 9: Detailed class-wise classification report on independent testing samples.",
    )
    _add_figure(
        doc,
        graphs_dir / "14_confusion_matrices.png",
        "Figure 16: Independent test-set confusion matrices comparing NDVI Thresholding and Random Forest.",
        width_in=6.1,
    )
    _add_figure(
        doc,
        graphs_dir / "15_accuracy_comparison.png",
        "Figure 17: Comparative accuracy metric bar chart on independent Chennai testing samples.",
        width_in=6.0,
    )

    # =========================================================================
    # 14. COMPARATIVE ANALYSIS & AREA STATISTICS
    # =========================================================================
    _add_heading_1(doc, "11. Comparative Analysis")
    _add_table(
        doc,
        ["Parameter", "NDVI Thresholding", "Random Forest (11 Predictors)"],
        [
            ["Classification Paradigm", "Rule-based univariate cutoff", "Supervised non-parametric ensemble"],
            ["Input Predictors", "1 (NDVI only)", "11 (B2–B12 + NDVI, SAVI, EVI, NDWI, NDBI)"],
            ["Training Requirement", "Development samples for threshold selection", "Labelled training samples + spatial CV"],
            ["Decision Mechanism", f"Single linear boundary (NDVI > {sel_thr:.2f})", "Ensemble of decision trees in 11-D space"],
            ["Overall Accuracy (Test)", f"{ndvi_row['overall_accuracy_pct']:.2f}%", f"{rf_row['overall_accuracy_pct']:.2f}%"],
            ["Cohen's Kappa (Test)", f"{ndvi_row['cohens_kappa']:.4f}", f"{rf_row['cohens_kappa']:.4f}"],
            ["Total Execution Time", f"{time_df.iloc[0]['total_sec']:.2f} s", f"{time_df.iloc[1]['total_sec']:.2f} s"],
        ],
        caption="Table 10: Methodological and computational comparison recorded on the identical workstation environment.",
    )

    area_rows = [
        [
            r["method"],
            r["class_name"],
            f"{int(r['pixel_count']):,}",
            f"{r['area_m2']:,.0f}",
            f"{r['area_ha']:,.2f}",
            f"{r['area_km2']:.2f}",
            f"{r['percentage']:.2f}%",
        ]
        for _, r in area_df.iterrows()
    ]
    _add_table(
        doc,
        ["Method", "Class", "Pixels (10 m)", "Area (m²)", "Area (ha)", "Area (km²)", "Share (%)"],
        area_rows,
        caption=f"Table 11: Vegetation and non-vegetation area statistics across Chennai (Total valid study area = {total_km2:.2f} km²).",
    )
    _add_figure(
        doc,
        graphs_dir / "17_vegetation_area_comparison.png",
        "Figure 18: Comparison of absolute vegetation/non-vegetation area (km²) and proportional coverage (%).",
        width_in=6.0,
    )

    agree_rows = [
        [
            r["category"],
            f"{int(r['pixel_count']):,}",
            f"{r['area_ha']:,.2f}",
            f"{r['area_km2']:.2f}",
            f"{r['percentage']:.2f}%",
        ]
        for _, r in agree_df.iterrows()
    ]
    _add_table(
        doc,
        ["Spatial Agreement / Disagreement Category", "Pixels", "Area (ha)", "Area (km²)", "Share (%)"],
        agree_rows,
        caption="Table 12: Pixel-by-pixel spatial agreement and disagreement area across Chennai.",
    )
    _add_figure(
        doc,
        maps_dir / "18_spatial_agreement_map.png",
        "Figure 19: Spatial agreement and disagreement map showing where NDVI thresholding and Random Forest diverge.",
        width_in=5.5,
    )

    # =========================================================================
    # 15. RESULTS AND DISCUSSION
    # =========================================================================
    _add_heading_1(doc, "12. Results and Discussion")
    top3_mdi = ", ".join(imp_df.head(3)["feature"].tolist())
    top3_pfi = ", ".join(imp_df.sort_values("pfi_importance_mean", ascending=False).head(3)["feature"].tolist())
    disagree_ndvi_only = agree_df[agree_df["code"] == 2].iloc[0]
    disagree_rf_only = agree_df[agree_df["code"] == 3].iloc[0]

    _add_para(
        doc,
        f"Evaluating both methods on the exact same spatial-block testing samples revealed a clear quantitative advantage for "
        f"supervised Random Forest ({rf_row['overall_accuracy_pct']:.2f}% OA, κ = {rf_row['cohens_kappa']:.3f}) over calibrated "
        f"NDVI thresholding ({ndvi_row['overall_accuracy_pct']:.2f}% OA, κ = {ndvi_row['cohens_kappa']:.3f}), yielding ΔOA = "
        f"{delta_oa:+.2f} percentage points. Critically, the NDVI-only Random Forest ablation achieved "
        f"{rf_ndvi_row['overall_accuracy_pct']:.2f}% OA (κ = {rf_ndvi_row['cohens_kappa']:.3f}), demonstrating that the "
        f"performance gain stems primarily from integrating multi-band SWIR, blue/green, soil-adjusted, and built-up/water indices "
        f"rather than decision-tree overfitting alone."
    )
    _add_para(
        doc,
        f"Feature importance diagnostics substantiate this physical interpretation: the top predictors by MDI were {top3_mdi}, "
        f"whereas test-set Permutation Feature Importance (PFI) ranked {top3_pfi} highest. Differences between MDI and PFI rankings "
        f"arise because NDVI, SAVI, and EVI are collinear transformations of NIR and Red reflectance; MDI splits credit across "
        f"correlated tree splits, while PFI isolates unique predictive drops when individual features are permuted. Note that high "
        f"importance indicates predictive contribution rather than causal ecological drivers."
    )
    _add_para(
        doc,
        f"Spatially, both methods strongly agreed across {total_agree_pct:.2f}% of Chennai—consistently identifying dense "
        f"urban forests in Guindy National Park, IIT Madras, and vegetated pockets of Pallikaranai Marsh, as well as the impervious "
        f"urban core. Disagreements occurred across {100.0 - total_agree_pct:.2f}% of pixels: {disagree_ndvi_only['percentage']:.2f}% "
        f"({disagree_ndvi_only['area_km2']:.2f} km²) were labeled Vegetation by NDVI thresholding alone (typically sparse mixed urban "
        f"pixels or bare/bright surfaces exceeding NDVI {sel_thr:.2f}), while {disagree_rf_only['percentage']:.2f}% "
        f"({disagree_rf_only['area_km2']:.2f} km²) were captured exclusively by Random Forest (e.g., shaded or soil-influenced dry "
        f"canopies where SAVI/EVI/SWIR patterns remained separable). Vectorized GeoPackage layers (NDVI_Threshold_Vegetation.gpkg and "
        f"RandomForest_Vegetation.gpkg) further preserve both outputs for direct GIS overlay in QGIS."
    )

    # =========================================================================
    # 16. LIMITATIONS
    # =========================================================================
    _add_heading_1(doc, "13. Limitations")
    _add_bullet(doc, "SWIR Spatial Resolution: ", "Sentinel-2 bands B11 and B12 have a native 20 m pixel size; bilinear resampling to 10 m aligns arrays geometrically without creating new 10 m spatial detail.")
    _add_bullet(doc, "Reference Product Temporal Lag: ", "ESA WorldCover v200 represents 2021 land cover whereas the Sentinel-2 composite captures Jan–Mar 2025. Rapid peri-urban construction or seasonal cropland fallowing introduces minor label noise in reference strata.")
    _add_bullet(doc, "Seasonal Phenology Sensitivity: ", "Post-monsoon dry-season imagery reduces cloud contamination but causes herbaceous grasslands and rain-fed croplands to senesce, blurring spectral boundaries with exposed soil.")
    _add_bullet(doc, "Absence of In-Situ GPS Survey: ", "Validation relies on satellite-derived ESA WorldCover strata rather than contemporaneous field GPS transects.")

    # =========================================================================
    # 17. CONCLUSION
    # =========================================================================
    _add_heading_1(doc, "14. Conclusion")
    _add_para(
        doc,
        f"This comparative study demonstrates that while calibrated NDVI thresholding (NDVI > {sel_thr:.2f}) offers rapid, "
        f"low-complexity baseline mapping ({time_df.iloc[0]['total_sec']:.2f} s total runtime, {ndvi_row['overall_accuracy_pct']:.2f}% "
        f"overall accuracy), supervised Random Forest classification utilizing 11 Sentinel-2 spectral bands and indices delivers "
        f"superior discrimination ({rf_row['overall_accuracy_pct']:.2f}% overall accuracy, κ = {rf_row['cohens_kappa']:.3f}) across "
        f"Chennai's heterogeneous coastal urban landscape. Multi-band integration mitigates background soil interference, urban shadow "
        f"ambiguity, and wet/impervious edge confusion, making Random Forest preferable for operational municipal green-cover "
        f"inventories while NDVI thresholding remains valuable for rapid exploratory screening."
    )

    # =========================================================================
    # 18. REFERENCES
    # =========================================================================
    _add_heading_1(doc, "15. References")
    refs = [
        "1. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "2. ESA Copernicus Sentinel-2 Mission & Level-2A Surface Reflectance Product Documentation. Copernicus Data Space Ecosystem (https://dataspace.copernicus.eu/).",
        "3. Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. Remote Sensing of Environment, 202, 18–27.",
        "4. Huete, A. R. (1988). A soil-adjusted vegetation index (SAVI). Remote Sensing of Environment, 25(3), 295–309.",
        "5. Huete, A., Didan, K., Miura, T., Rodriguez, E. P., Gao, X., & Ferreira, L. G. (2002). Overview of the radiometric and biophysical performance of the MODIS vegetation indices (EVI). Remote Sensing of Environment, 83(1–2), 195–213.",
        "6. India Space Academy (2026). Project Guidelines: P5 — Comparison of NDVI Thresholding and Random Forest Classification. Department of Space Education.",
        "7. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. International Journal of Remote Sensing, 17(7), 1425–1432.",
        "8. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "9. Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. NASA Special Publication, 351, 309.",
        "10. Zanaga, D., Van De Kerchove, R., Daems, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo (https://esa-worldcover.org/).",
        "11. Zha, Y., Gao, J., & Ni, S. (2003). Use of normalized difference built-up index in automatically mapping urban areas from TM imagery. International Journal of Remote Sensing, 24(3), 583–594.",
    ]
    for ref in refs:
        _add_para(doc, ref, space_after=4)

    docx_path = report_dir / "corrected_project_report.docx"
    pdf_path = report_dir / "corrected_project_report.pdf"
    doc.save(docx_path)
    if "--docx-only" not in sys.argv:
        _export_docx_to_pdf_word(docx_path, pdf_path)
    return docx_path, pdf_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dx, pd_out = build_report(root)
    print("Generated report:", dx, pd_out)
