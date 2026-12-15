# Final Quality Control Report — Project P5

**Overall QC Status:** ALL 20 CHECKS PASSED
**Configuration:** `config/project_config.yaml`
**Corrected Outputs:** `outputs/corrected`

| # | Check | Status | Details |
|---|---|---|---|
| 1 | Required input files exist | **PASS** | All 6 core inputs present |
| 2 | All raster files readable | **PASS** | Verified 10 GeoTIFFs |
| 3 | Raster dimensions valid | **PASS** | shape=(4235, 2164) (height x width) |
| 4 | CRS matches project config | **PASS** | raster_crs=EPSG:32644, config_crs=EPSG:32644 |
| 5 | Study boundary geometry consistent | **PASS** | Chennai boundary area=441.022 km2 |
| 6 | Acquisition metadata matches config | **PASS** | date_range=2025-01-01/2025-03-31, crs=EPSG:32644 |
| 7 | Reference dataset year documented | **PASS** | reference_dataset=ESA WorldCover 10m v200, year=2021 |
| 8 | Sample counts match CSV files | **PASS** | all=890, dev=608, test=282 |
| 9 | Dev and test spatial blocks do not overlap | **PASS** | dev_blocks=86, test_blocks=45, overlap=0 |
| 10 | Confusion matrices match predictions | **PASS** | NDVI CM=[[123, 20], [42, 97]] |
| 11 | Accuracy values match confusion matrices | **PASS** | NDVI OA=78.01%, Kappa=0.5592 |
| 12 | Area statistics match raster pixel counts | **PASS** | RF veg_px=1819582, area_km2=181.9582 |
| 13 | Maps and graphs exist | **PASS** | maps=12, graphs=7 |
| 14 | Notebook executes with real outputs | **PASS** | code_cells=8, all_have_outputs=True |
| 15 | Corrected PDF & DOCX reports exist | **PASS** | pdf_bytes=3487427 |
| 16 | Corrected PowerPoint exists | **PASS** | slides=14 |
| 17 | Report values match generated CSVs | **PASS** | Found 78.01% and 82.98% in DOCX |
| 18 | No stale 2026 GEE dates remain | **PASS** | No '2026' found in gee/satellite_data_export.js |
| 19 | No unsupported GEE execution claims | **PASS** | GEE status explicitly documented as PENDING |
| 20 | All outputs have valid provenance | **PASS** | log_lines=73 |
