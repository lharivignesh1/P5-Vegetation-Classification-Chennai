"""
Satellite raster preprocessing and validation utilities for Project P5.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask

LOGGER = logging.getLogger(__name__)

EXPECTED_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


class MissingInputError(FileNotFoundError):
    """Raised when required satellite imagery or reference data files are missing."""


def validate_inputs(
    satellite_tif: Path,
    boundary_file: Path,
    worldcover_tif: Path | None = None,
) -> None:
    """Validate existence and readability of mandatory input files with helpful errors."""
    missing_messages: list[str] = []
    if not satellite_tif.exists():
        missing_messages.append(
            f"Missing Sentinel-2 GeoTIFF: {satellite_tif}\n"
            "  How to obtain:\n"
            "  1) Run `python src/data_acquisition.py` to download Copernicus Sentinel-2 L2A via STAC, OR\n"
            "  2) Authenticate Google Earth Engine (`earthengine authenticate`), run `gee/satellite_data_export.js`, "
            "and place the exported GeoTIFF at data/satellite/Chennai_Sentinel2_L2A_Median_10m.tif."
        )
    if not boundary_file.exists():
        missing_messages.append(
            f"Missing Chennai AOI boundary file: {boundary_file}\n"
            "  How to obtain: Run `python src/data_acquisition.py` or download Chennai boundary from GADM/OSM."
        )
    if worldcover_tif is not None and not worldcover_tif.exists():
        missing_messages.append(
            f"Missing independent ESA WorldCover raster: {worldcover_tif}\n"
            "  How to obtain: Run `python src/data_acquisition.py` or export ESA/WorldCover/v200 from GEE."
        )

    if missing_messages:
        raise MissingInputError("\n\n".join(missing_messages))


def load_and_preprocess_satellite(
    satellite_tif: Path,
    boundary_file: Path,
    stats_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any], dict[str, Any]]:
    """
    Load Sentinel-2 multiband GeoTIFF, verify spatial reference and reflectance range,
    clip/mask strictly to the Chennai boundary, and return band arrays and common valid mask.
    """
    validate_inputs(satellite_tif, boundary_file)

    with rasterio.open(satellite_tif) as src:
        profile = src.profile.copy()
        crs = src.crs
        transform = src.transform
        height, width = src.height, src.width
        res_x, res_y = src.res
        bounds = src.bounds
        band_count = src.count
        descriptions = list(src.descriptions)
        src_nodata = src.nodata
        raw_data = src.read().astype(np.float32)

    if band_count != len(EXPECTED_BANDS):
        raise ValueError(
            f"Expected {len(EXPECTED_BANDS)} bands {EXPECTED_BANDS} in {satellite_tif}, got {band_count}."
        )
    if crs is None:
        raise ValueError(f"Raster {satellite_tif} is missing a Coordinate Reference System (CRS).")

    # Handle explicit sentinel NoData values or unscaled reflectance (> 1.5 suggests 0-10000 scale)
    if src_nodata is not None and not np.isnan(src_nodata):
        raw_data = np.where(raw_data == src_nodata, np.nan, raw_data)

    finite_vals = raw_data[np.isfinite(raw_data)]
    if finite_vals.size == 0:
        raise ValueError(f"No finite pixel values found in {satellite_tif}.")
    if float(np.nanpercentile(finite_vals, 99)) > 2.0:
        LOGGER.info("Detected DN reflectance scale (>2.0); scaling by 0.0001 to [0, 1].")
        raw_data = raw_data * np.float32(0.0001)

    # Clip/mask to AOI boundary
    aoi_gdf = gpd.read_file(boundary_file).to_crs(crs)
    aoi_mask = geometry_mask(
        aoi_gdf.geometry,
        out_shape=(height, width),
        transform=transform,
        invert=True,
    )

    # Valid pixel mask: inside AOI, finite across all 6 bands, physical reflectance in [0, 1]
    in_range = np.all(np.isfinite(raw_data) & (raw_data >= 0.0) & (raw_data <= 1.0), axis=0)
    non_zero = np.sum(np.where(np.isfinite(raw_data), raw_data, 0.0), axis=0) > 0.0
    valid_mask = aoi_mask & in_range & non_zero

    bands: dict[str, np.ndarray] = {}
    for idx, bname in enumerate(EXPECTED_BANDS):
        arr = np.where(valid_mask, raw_data[idx], np.nan).astype(np.float32)
        bands[bname] = arr

    metadata: dict[str, Any] = {
        "file": str(satellite_tif),
        "crs": crs.to_string(),
        "resolution_m": [float(res_x), float(res_y)],
        "width": int(width),
        "height": int(height),
        "bounds": [float(bounds.left), float(bounds.bottom), float(bounds.right), float(bounds.top)],
        "band_names": EXPECTED_BANDS,
        "band_descriptions": descriptions,
        "aoi_pixels": int(aoi_mask.sum()),
        "valid_pixels": int(valid_mask.sum()),
        "invalid_aoi_pixels": int((aoi_mask & ~valid_mask).sum()),
        "pixel_area_m2": float(abs(res_x * res_y)),
    }

    profile.update(dtype="float32", nodata=np.nan, count=1, compress="deflate", tiled=True)

    if stats_dir is not None:
        stats_dir.mkdir(parents=True, exist_ok=True)
        with (stats_dir / "raster_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    LOGGER.info(
        "Loaded Sentinel-2 imagery (%dx%d, CRS=%s, res=%.1fm, valid=%d px)",
        width,
        height,
        crs.to_string(),
        res_x,
        int(valid_mask.sum()),
    )
    return bands, valid_mask, profile, metadata


def verify_raster_alignment(reference_tif: Path, target_tif: Path) -> bool:
    """Verify CRS, resolution, shape, transform, and bounds match between two rasters."""
    with rasterio.open(reference_tif) as ref, rasterio.open(target_tif) as tgt:
        aligned = (
            ref.crs == tgt.crs
            and ref.width == tgt.width
            and ref.height == tgt.height
            and ref.transform.almost_equals(tgt.transform)
        )
        if not aligned:
            raise ValueError(
                f"Raster misalignment between {reference_tif.name} and {target_tif.name}: "
                f"ref=({ref.crs}, {ref.width}x{ref.height}, {ref.transform}), "
                f"tgt=({tgt.crs}, {tgt.width}x{tgt.height}, {tgt.transform})"
            )
    return True
