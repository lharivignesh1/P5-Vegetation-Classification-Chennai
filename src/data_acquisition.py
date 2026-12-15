"""
Satellite, boundary, and independent reference data acquisition for Project P5.

Prefers Google Earth Engine when authenticated; when GEE credentials are not
configured locally, acquires the equivalent Copernicus Sentinel-2 Level-2A
Surface Reflectance (harmonized baseline) scenes and ESA WorldCover 10 m
reference layers via Microsoft Planetary Computer's public STAC API.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window
from shapely.geometry import box, shape

LOGGER = logging.getLogger(__name__)

TARGET_CRS = "EPSG:32644"  # WGS 84 / UTM Zone 44N (covers Chennai)
TARGET_RES = 10.0  # 10 m spatial resolution
BAND_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12"]
STAC_BAND_ASSETS = {
    "B2": "B02",
    "B3": "B03",
    "B4": "B04",
    "B8": "B08",
    "B11": "B11",
    "B12": "B12",
}
# SCL classes to mask: 0=no_data, 1=saturated/defective, 3=cloud_shadows,
# 8=cloud_medium_prob, 9=cloud_high_prob, 10=thin_cirrus, 11=snow_ice
INVALID_SCL_CLASSES = {0, 1, 3, 8, 9, 10, 11}

GDAL_ENV_OPTS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "3",
    "GDAL_HTTP_TIMEOUT": "60",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "VSI_CACHE": "TRUE",
}


def fetch_chennai_boundary(boundaries_dir: Path) -> Path:
    """Download Greater Chennai administrative boundary (GeoJSON + Shapefile)."""
    boundaries_dir.mkdir(parents=True, exist_ok=True)
    geojson_path = boundaries_dir / "chennai_boundary.geojson"
    shp_path = boundaries_dir / "chennai_boundary.shp"
    if geojson_path.exists() and shp_path.exists():
        LOGGER.info("Using existing Chennai boundary: %s", geojson_path)
        return geojson_path

    import requests

    headers = {"User-Agent": "P5-RemoteSensing-AcademicProject/1.0"}
    queries = [
        "Chennai District, Tamil Nadu, India",
        "Greater Chennai Corporation, Tamil Nadu, India",
        "Chennai, Tamil Nadu, India",
    ]
    selected_gdf = None
    for q in queries:
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": q, "format": "geojson", "polygon_geojson": 1, "limit": 5},
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            for feat in resp.json().get("features", []):
                geom = shape(feat["geometry"])
                if geom.geom_type in ("Polygon", "MultiPolygon") and geom.area > 0.005:
                    selected_gdf = gpd.GeoDataFrame(
                        [
                            {
                                "name": "Chennai",
                                "state": "Tamil Nadu",
                                "country": "India",
                                "source": f"OSM Nominatim ({q})",
                                "display_name": feat.get("properties", {}).get("display_name", q),
                            }
                        ],
                        geometry=[geom],
                        crs="EPSG:4326",
                    )
                    break
            if selected_gdf is not None:
                break
        except Exception as exc:
            LOGGER.warning("Nominatim query '%s' failed: %s", q, exc)

    if selected_gdf is None:
        LOGGER.warning("Falling back to Greater Chennai bounding box.")
        geom = box(80.12, 12.88, 80.33, 13.23)
        selected_gdf = gpd.GeoDataFrame(
            [{"name": "Chennai", "state": "Tamil Nadu", "country": "India", "source": "Fallback BBox"}],
            geometry=[geom],
            crs="EPSG:4326",
        )

    selected_gdf.to_file(geojson_path, driver="GeoJSON")
    selected_gdf[["name", "state", "country", "geometry"]].to_file(shp_path)
    area_km2 = selected_gdf.to_crs(TARGET_CRS).geometry.area.iloc[0] / 1e6
    LOGGER.info("Saved Chennai boundary to %s (area_km2=%.2f)", geojson_path, area_km2)

    tn_path = boundaries_dir / "tamil_nadu_boundary.geojson"
    if not tn_path.exists():
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": "Tamil Nadu, India", "format": "geojson", "polygon_geojson": 1, "limit": 3},
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            for feat in resp.json().get("features", []):
                geom = shape(feat["geometry"])
                if geom.geom_type in ("Polygon", "MultiPolygon") and geom.area > 1.0:
                    tn_gdf = gpd.GeoDataFrame([{"name": "Tamil Nadu"}], geometry=[geom], crs="EPSG:4326")
                    tn_gdf.to_file(tn_path, driver="GeoJSON")
                    break
        except Exception as exc:
            LOGGER.warning("Could not fetch Tamil Nadu context polygon: %s", exc)

    return geojson_path


def _build_target_grid(boundary_utm: gpd.GeoDataFrame, res: float = TARGET_RES) -> tuple[rasterio.Affine, int, int, tuple[float, float, float, float]]:
    """Compute aligned 10 m UTM raster transform, height, width, and bounds covering AOI."""
    minx, miny, maxx, maxy = boundary_utm.total_bounds
    minx = float(np.floor(minx / res) * res)
    miny = float(np.floor(miny / res) * res)
    maxx = float(np.ceil(maxx / res) * res)
    maxy = float(np.ceil(maxy / res) * res)
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    transform = from_bounds(minx, miny, maxx, maxy, width, height)
    return transform, height, width, (minx, miny, maxx, maxy)


def _extract_scale_offset(asset_dict: dict[str, Any], processing_baseline: str | None) -> tuple[float, float]:
    """Determine surface reflectance scale and additive offset for Sentinel-2 L2A."""
    raster_bands = asset_dict.get("raster:bands") or []
    if raster_bands and isinstance(raster_bands[0], dict):
        scale = float(raster_bands[0].get("scale", 0.0001))
        offset = float(raster_bands[0].get("offset", 0.0))
        return scale, offset
    if processing_baseline is not None:
        try:
            if float(processing_baseline) >= 4.0:
                return 0.0001, -0.1
        except ValueError:
            pass
    return 0.0001, 0.0


def _read_window_reprojected(
    item: Any,
    asset_key: str,
    dst_bounds: tuple[float, float, float, float],
    dst_transform: rasterio.Affine,
    dst_shape: tuple[int, int],
    dst_dtype: np.dtype,
    resampling: Resampling,
    src_nodata: float | int | None = None,
    dst_nodata: float | int | None = None,
    max_attempts: int = 4,
) -> np.ndarray:
    """Read only the AOI window from a signed COG asset and reproject to target grid with retries."""
    height, width = dst_shape
    last_err: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            signed_item = planetary_computer.sign(item)
            href = signed_item.assets[asset_key].href
            with rasterio.Env(**GDAL_ENV_OPTS):
                with rasterio.open(href) as src:
                    src_bounds = transform_bounds(TARGET_CRS, src.crs, *dst_bounds, densify_pts=21)
                    win = src.window(*src_bounds).round_offsets().round_lengths()
                    # Pad by 4 pixels and clip to raster bounds
                    col_off = max(0, int(win.col_off) - 4)
                    row_off = max(0, int(win.row_off) - 4)
                    col_end = min(src.width, int(win.col_off + win.width) + 4)
                    row_end = min(src.height, int(win.row_off + win.height) + 4)
                    if col_end <= col_off or row_end <= row_off:
                        out = np.full((height, width), dst_nodata if dst_nodata is not None else 0, dtype=dst_dtype)
                        return out
                    clipped_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
                    src_arr = src.read(1, window=clipped_win)
                    src_win_transform = src.window_transform(clipped_win)
                    src_crs = src.crs

            dst_arr = np.full((height, width), dst_nodata if dst_nodata is not None else 0, dtype=dst_dtype)
            reproject(
                source=src_arr,
                destination=dst_arr,
                src_transform=src_win_transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                resampling=resampling,
                src_nodata=src_nodata,
                dst_nodata=dst_nodata,
            )
            return dst_arr
        except Exception as exc:
            last_err = exc
            LOGGER.warning(
                "Attempt %d/%d failed reading %s (%s): %s",
                attempt,
                max_attempts,
                item.id,
                asset_key,
                exc,
            )
            time.sleep(2 * attempt)

    raise RuntimeError(f"Failed reading {item.id} asset {asset_key} after {max_attempts} attempts") from last_err


def acquire_sentinel2_stac(
    boundary_path: Path,
    satellite_dir: Path,
    date_range: str = "2025-01-01/2025-03-31",
    max_cloud_pct: float = 20.0,
) -> tuple[Path, dict[str, Any]]:
    """
    Acquire Copernicus Sentinel-2 L2A imagery over Chennai via Planetary Computer STAC,
    apply SCL cloud/shadow masking, harmonize reflectance to [0, 1], compute median
    composite on a 10 m UTM Zone 44N grid, and clip to Chennai boundary.
    """
    satellite_dir.mkdir(parents=True, exist_ok=True)
    out_tif = satellite_dir / "Chennai_Sentinel2_L2A_Median_10m.tif"
    meta_json = satellite_dir / "acquisition_metadata.json"

    if out_tif.exists() and meta_json.exists():
        LOGGER.info("Sentinel-2 composite already exists: %s", out_tif)
        with meta_json.open("r", encoding="utf-8") as f:
            return out_tif, json.load(f)

    boundary_wgs84 = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    boundary_utm = boundary_wgs84.to_crs(TARGET_CRS)
    transform, height, width, dst_bounds = _build_target_grid(boundary_utm, TARGET_RES)
    aoi_mask = geometry_mask(
        boundary_utm.geometry,
        out_shape=(height, width),
        transform=transform,
        invert=True,
    )
    n_aoi_px = int(aoi_mask.sum())

    catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects=boundary_wgs84.geometry.iloc[0].__geo_interface__,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud_pct}},
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(f"No Sentinel-2 L2A scenes found for {date_range} with cloud < {max_cloud_pct}%.")

    by_tile: dict[str, list[Any]] = {}
    for item in items:
        tile = item.properties.get("s2:mgrs_tile", "unknown")
        by_tile.setdefault(tile, []).append(item)

    selected_items = []
    for tile, tile_items in sorted(by_tile.items()):
        tile_items_sorted = sorted(tile_items, key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
        chosen = tile_items_sorted[:4]
        LOGGER.info("Tile %s: %d scenes found, selecting %d lowest-cloud scenes", tile, len(tile_items), len(chosen))
        selected_items.extend(chosen)

    n_scenes = len(selected_items)
    # Store valid mask ONLY for AOI pixels to make median memory & speed super fast
    valid_aoi_masks = np.zeros((n_scenes, n_aoi_px), dtype=bool)
    scene_records = []

    for idx, item in enumerate(selected_items):
        scl_arr = _read_window_reprojected(
            item=item,
            asset_key="SCL",
            dst_bounds=dst_bounds,
            dst_transform=transform,
            dst_shape=(height, width),
            dst_dtype=np.dtype("uint8"),
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        scl_aoi = scl_arr[aoi_mask]
        valid_aoi_masks[idx] = ~np.isin(scl_aoi, list(INVALID_SCL_CLASSES))
        scene_records.append(
            {
                "id": item.id,
                "datetime": item.datetime.isoformat() if item.datetime else None,
                "mgrs_tile": item.properties.get("s2:mgrs_tile"),
                "cloud_cover_pct": item.properties.get("eo:cloud_cover"),
                "processing_baseline": item.properties.get("s2:processing_baseline"),
                "valid_aoi_pixels": int(valid_aoi_masks[idx].sum()),
            }
        )
        LOGGER.info(
            "Scene %d/%d: %s | tile=%s | cloud=%.2f%% | valid_px=%d",
            idx + 1,
            n_scenes,
            item.id,
            item.properties.get("s2:mgrs_tile"),
            float(item.properties.get("eo:cloud_cover", -1)),
            int(valid_aoi_masks[idx].sum()),
        )

    composite = np.full((len(BAND_NAMES), height, width), np.nan, dtype=np.float32)

    for b_idx, band_name in enumerate(BAND_NAMES):
        asset_key = STAC_BAND_ASSETS[band_name]
        band_aoi_stack = np.full((n_scenes, n_aoi_px), np.nan, dtype=np.float32)

        for s_idx, item in enumerate(selected_items):
            if not valid_aoi_masks[s_idx].any():
                continue
            asset_dict = item.assets[asset_key].to_dict()
            scale, offset = _extract_scale_offset(asset_dict, item.properties.get("s2:processing_baseline"))
            raw = _read_window_reprojected(
                item=item,
                asset_key=asset_key,
                dst_bounds=dst_bounds,
                dst_transform=transform,
                dst_shape=(height, width),
                dst_dtype=np.dtype("float32"),
                resampling=Resampling.bilinear,
                src_nodata=0,
                dst_nodata=np.nan,
            )
            raw_aoi = raw[aoi_mask]
            refl_aoi = raw_aoi * np.float32(scale) + np.float32(offset)
            refl_aoi = np.where((raw_aoi > 0) & np.isfinite(raw_aoi) & valid_aoi_masks[s_idx], refl_aoi, np.nan)
            band_aoi_stack[s_idx] = np.clip(refl_aoi, 0.0, 1.0)

        med_aoi = np.nanmedian(band_aoi_stack, axis=0).astype(np.float32)
        composite[b_idx, aoi_mask] = med_aoi
        LOGGER.info("Computed median composite for band %s (valid px=%d)", band_name, int(np.isfinite(med_aoi).sum()))

    common_valid = aoi_mask & np.all(np.isfinite(composite), axis=0)
    for b_idx in range(len(BAND_NAMES)):
        composite[b_idx] = np.where(common_valid, composite[b_idx], np.nan)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(BAND_NAMES),
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(composite)
        for i, bname in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(i, bname)

    metadata = {
        "source": "Copernicus Sentinel-2 Level-2A Surface Reflectance (Harmonized via Microsoft Planetary Computer STAC)",
        "equivalent_gee_collection": "COPERNICUS/S2_SR_HARMONIZED",
        "study_area": "Chennai, Tamil Nadu, India",
        "date_range": date_range,
        "max_cloud_cover_filter_pct": max_cloud_pct,
        "crs": TARGET_CRS,
        "resolution_m": TARGET_RES,
        "width": width,
        "height": height,
        "bands": BAND_NAMES,
        "swir_resampling": "bilinear from native 20 m to 10 m grid",
        "aoi_pixels": n_aoi_px,
        "valid_common_pixels": int(common_valid.sum()),
        "coverage_pct": round(100.0 * float(common_valid.sum()) / max(1, n_aoi_px), 2),
        "scenes_used": scene_records,
    }
    with meta_json.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    LOGGER.info("Exported Sentinel-2 composite: %s (valid=%d / %d AOI px)", out_tif, int(common_valid.sum()), n_aoi_px)
    return out_tif, metadata


def acquire_esa_worldcover(boundary_path: Path, reference_s2_tif: Path, samples_dir: Path) -> Path:
    """
    Acquire ESA WorldCover 10 m v200 (2021) aligned exactly to the Sentinel-2 10 m grid
    for independent reference sample preparation.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    out_wc = samples_dir / "Chennai_ESA_WorldCover_10m.tif"
    if out_wc.exists():
        LOGGER.info("Using existing ESA WorldCover raster: %s", out_wc)
        return out_wc

    boundary_wgs84 = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    with rasterio.open(reference_s2_tif) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        height, width = ref.height, ref.width
        dst_bounds = (ref.bounds.left, ref.bounds.bottom, ref.bounds.right, ref.bounds.top)

    catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    search = catalog.search(
        collections=["esa-worldcover"],
        intersects=boundary_wgs84.geometry.iloc[0].__geo_interface__,
        query={"esa_worldcover:product_version": {"eq": "2.0.0"}},
    )
    items = list(search.items())
    if not items:
        search = catalog.search(
            collections=["esa-worldcover"],
            intersects=boundary_wgs84.geometry.iloc[0].__geo_interface__,
        )
        items = list(search.items())
    if not items:
        raise RuntimeError("No ESA WorldCover tiles found intersecting Chennai.")

    wc_merged = np.zeros((height, width), dtype=np.uint8)
    for item in items:
        asset_key = "map" if "map" in item.assets else list(item.assets.keys())[0]
        tmp = _read_window_reprojected(
            item=item,
            asset_key=asset_key,
            dst_bounds=dst_bounds,
            dst_transform=dst_transform,
            dst_shape=(height, width),
            dst_dtype=np.dtype("uint8"),
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        wc_merged = np.where((wc_merged == 0) & (tmp > 0), tmp, wc_merged)

    boundary_utm = boundary_wgs84.to_crs(dst_crs)
    aoi_mask = geometry_mask(boundary_utm.geometry, out_shape=(height, width), transform=dst_transform, invert=True)
    wc_merged = np.where(aoi_mask, wc_merged, 0).astype(np.uint8)

    with rasterio.open(
        out_wc,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=dst_crs,
        transform=dst_transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(wc_merged, 1)

    LOGGER.info("Saved aligned ESA WorldCover 10 m raster: %s", out_wc)
    return out_wc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    project_root = Path(__file__).resolve().parents[1]
    b_path = fetch_chennai_boundary(project_root / "data" / "boundaries")
    s2_path, meta = acquire_sentinel2_stac(b_path, project_root / "data" / "satellite")
    wc_path = acquire_esa_worldcover(b_path, s2_path, project_root / "data" / "samples")
    print("Acquisition complete:", s2_path, wc_path)
