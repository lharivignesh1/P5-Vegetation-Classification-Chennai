"""
Authoritative configuration loader and GEE script generator for Project P5.

Ensures that both the Python processing pipeline and `gee/satellite_data_export.js`
use identical parameters from `config/project_config.yaml`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_project_config(project_root: Path) -> dict[str, Any]:
    """Load `config/project_config.yaml` from the project root."""
    cfg_path = project_root / "config" / "project_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Authoritative config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def generate_gee_script(project_root: Path, cfg: dict[str, Any] | None = None) -> Path:
    """
    Generate `gee/satellite_data_export.js` directly from `config/project_config.yaml`
    so GEE and Python parameters never diverge.
    """
    if cfg is None:
        cfg = load_project_config(project_root)

    bands_js = json.dumps(cfg["required_bands"])
    start_date = cfg["start_date"]
    gee_end_date = cfg["gee_end_date_exclusive"]
    end_date_incl = cfg["end_date"]
    cloud_thr = int(round(float(cfg["cloud_threshold"])))
    collection = cfg["satellite_collection"]
    target_crs = cfg["target_crs"]
    target_res = int(round(float(cfg["target_resolution"])))
    asset_id = cfg.get("gee_asset_id", "projects/YOUR_GEE_CLOUD_PROJECT_ID/assets/chennai_boundary")
    export_folder = cfg.get("gee_export_folder", "P5_Chennai_Vegetation")
    export_prefix = cfg.get("gee_export_prefix", "Chennai_Sentinel2_L2A_Median_10m")

    js_content = f"""// ============================================================================
// AUTO-GENERATED FROM config/project_config.yaml — DO NOT EDIT MANUALLY
// Regenerate via: python -c "from pathlib import Path; from src.config_loader import generate_gee_script; generate_gee_script(Path('.'))"
// ============================================================================
// Project P5: Comparative Assessment of NDVI Thresholding and Random Forest
//             Machine Learning for Vegetation Mapping Using Sentinel-2 Imagery
// Study Area : {cfg["study_area"]}
// Platform   : Google Earth Engine (Code Editor - JavaScript API)
// Collection : {collection} (Sentinel-2 Level-2A)
// Period     : {start_date} to {end_date_incl} (filterDate exclusive end: {gee_end_date})
// ============================================================================

// 1. Define Area of Interest (AOI): Exact Chennai Administrative Boundary
//
// OPTION 1 (Recommended — Exact Match to Local Project Boundary):
//   Upload `data/boundaries/chennai_boundary.geojson` (or `.shp`) to your
//   Google Earth Engine Assets as `chennai_boundary` and set `BOUNDARY_SOURCE = 'ASSET'`.
//   Steps: GEE Code Editor -> Assets tab -> NEW -> Shape files / GeoJSON ->
//          Upload `data/boundaries/chennai_boundary.shp` (with .dbf/.shx/.prj)
//          -> Set Asset ID below.
//
// OPTION 2 (Authoritative Built-in EE Dataset — Requires Boundary Verification):
//   Uses `FAO/GAUL/2015/level2` filtered to Tamil Nadu / Chennai.
//   Note: FAO GAUL 2015 Chennai District represents the pre-expansion core district
//   (~174 km2) whereas `data/boundaries/chennai_boundary.geojson` (OSM Nominatim,
//   441.02 km2) covers the expanded Greater Chennai District. Always compare area
//   and extent before substituting Option 2 for Option 1.

var BOUNDARY_SOURCE = 'ASSET'; // 'ASSET' (Option 1, exact) or 'GAUL' (Option 2)
var CHENNAI_ASSET_ID = '{asset_id}';

var aoiFeatureCollection;
if (BOUNDARY_SOURCE === 'ASSET') {{
  aoiFeatureCollection = ee.FeatureCollection(CHENNAI_ASSET_ID);
}} else {{
  // Option 2: FAO GAUL Second-Level Administrative Units (Chennai District)
  aoiFeatureCollection = ee.FeatureCollection('FAO/GAUL/2015/level2')
    .filter(ee.Filter.eq('ADM1_NAME', 'Tamil Nadu'))
    .filter(ee.Filter.eq('ADM2_NAME', 'Chennai'));
}}

var aoi = aoiFeatureCollection.geometry();
print('Selected AOI source:', BOUNDARY_SOURCE);
print('AOI area (km2):', aoi.area(1).divide(1e6));

Map.centerObject(aoi, 11);
Map.addLayer(aoi, {{color: 'red'}}, 'Chennai AOI Boundary (' + BOUNDARY_SOURCE + ')', true);

// 2. Acquisition Parameters (Synced with config/project_config.yaml)
// Post-Northeast Monsoon clear dry-season window (Jan - Mar 2025)
// Note: ee.ImageCollection.filterDate(start, end) uses an EXCLUSIVE end date.
var START_DATE = '{start_date}';
var END_DATE   = '{gee_end_date}';
var MAX_CLOUD_PCT = {cloud_thr};
var REQUIRED_BANDS = {bands_js};

// 3. Cloud & Cloud-Shadow Masking Function using SCL + QA60
//    - QA60: Bit 10 (opaque clouds), Bit 11 (cirrus clouds)
//    - SCL : Excludes 0 (no data), 1 (saturated/defective), 3 (cloud shadow),
//            8 (cloud medium prob), 9 (cloud high prob), 10 (thin cirrus), 11 (snow/ice)
//    - Note: COPERNICUS/S2_SR_HARMONIZED already harmonizes Processing Baseline >= 04.00
//            BOA reflectance offsets prior to scaling by 0.0001.
function maskSentinel2SR(image) {{
  var qa = image.select('QA60');
  var scl = image.select('SCL');

  var cloudBitMask = 1 << 10;
  var cirrusBitMask = 1 << 11;
  var qaMask = qa.bitwiseAnd(cloudBitMask).eq(0)
    .and(qa.bitwiseAnd(cirrusBitMask).eq(0));

  var sclMask = scl.neq(0)
    .and(scl.neq(1))
    .and(scl.neq(3))
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));

  var scaled = image.select(REQUIRED_BANDS)
    .multiply(0.0001)
    .updateMask(qaMask.and(sclMask));

  return scaled.copyProperties(image, ['system:time_start']);
}}

// 4. Load & Filter {collection} Collection
var s2Collection = ee.ImageCollection('{collection}')
  .filterBounds(aoi)
  .filterDate(START_DATE, END_DATE)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_CLOUD_PCT))
  .map(maskSentinel2SR);

print('Filtered Sentinel-2 L2A scenes count (2025-01-01 to 2025-03-31):', s2Collection.size());

// 5. Generate Median Composite and Clip to Exact Chennai AOI
// IMPORTANT: B11 and B12 have native 20 m spatial resolution. Exporting at
// scale={target_res} m aligns all 6 bands to a common {target_res} m grid in {target_crs};
// this is grid alignment only and does NOT create genuine 10 m SWIR information.
var s2Composite = s2Collection.median()
  .select(REQUIRED_BANDS)
  .clip(aoi)
  .toFloat();

// 6. Visual Inspection Composites (True-Colour & False-Colour)
Map.addLayer(
  s2Composite,
  {{bands: ['B4', 'B3', 'B2'], min: 0.02, max: 0.28, gamma: 1.15}},
  'Sentinel-2 True Colour Composite (B4-B3-B2, Jan-Mar 2025)'
);

Map.addLayer(
  s2Composite,
  {{bands: ['B8', 'B4', 'B3'], min: 0.03, max: 0.42, gamma: 1.15}},
  'Sentinel-2 False Colour Composite (B8-B4-B3, Jan-Mar 2025)'
);

var ndviPreview = s2Composite.normalizedDifference(['B8', 'B4']).rename('NDVI');
Map.addLayer(
  ndviPreview,
  {{min: -0.2, max: 0.8, palette: ['#8c510a', '#d8b365', '#f6e8c3', '#a1d76a', '#1b7837']}},
  'NDVI Preview (Jan-Mar 2025)',
  false
);

// 7. Reference Land-Cover Layers (Note: Satellite-Derived Products, Not Field Ground Truth)
var worldcover = ee.ImageCollection('ESA/WorldCover/v200').first().clip(aoi);
Map.addLayer(worldcover, {{}}, 'ESA WorldCover 10m (2021 Historical Reference)', false);

var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(aoi)
  .filterDate(START_DATE, END_DATE)
  .select('label')
  .mode()
  .clip(aoi);
Map.addLayer(
  dw,
  {{min: 0, max: 8, palette: [
    '#419BDF', '#397D49', '#88B053', '#7A87C6',
    '#E49635', '#DFC35A', '#C4281B', '#A59B8F', '#B39FE1'
  ]}},
  'Dynamic World Mode (Jan-Mar 2025)',
  false
);

// 8. Export Multiband Sentinel-2 GeoTIFF at {target_res} m Resolution ({target_crs})
Export.image.toDrive({{
  image: s2Composite,
  description: '{export_prefix}',
  folder: '{export_folder}',
  fileNamePrefix: '{export_prefix}',
  region: aoi,
  scale: {target_res},
  crs: '{target_crs}',
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF'
}});

// Optional: Export ESA WorldCover 10 m (2021) reference raster aligned to {target_crs}
Export.image.toDrive({{
  image: worldcover.select('Map'),
  description: 'Chennai_ESA_WorldCover_10m',
  folder: '{export_folder}',
  fileNamePrefix: 'Chennai_ESA_WorldCover_10m',
  region: aoi,
  scale: {target_res},
  crs: '{target_crs}',
  maxPixels: 1e10,
  fileFormat: 'GeoTIFF'
}});
"""
    out_path = project_root / "gee" / "satellite_data_export.js"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(js_content, encoding="utf-8")
    return out_path
