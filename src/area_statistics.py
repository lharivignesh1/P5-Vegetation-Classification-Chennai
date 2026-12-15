"""
Vegetation Area Analysis, Spatial Agreement/Disagreement, and Vectorization for Project P5.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

from ndvi_classification import NODATA_UINT8

LOGGER = logging.getLogger(__name__)


def compute_area_statistics(
    ndvi_cls: np.ndarray,
    rf_cls: np.ndarray,
    transform: rasterio.Affine,
    stats_dir: Path,
    rasters_dir: Path | None = None,
    base_profile: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate vegetation and non-vegetation area (m2, ha, km2, %) for both methods
    over their common valid pixel mask, plus spatial agreement/disagreement statistics.
    """
    stats_dir.mkdir(parents=True, exist_ok=True)
    pixel_area_m2 = float(abs(transform.a * transform.e))

    common_valid = (ndvi_cls != NODATA_UINT8) & (rf_cls != NODATA_UINT8)
    total_valid_px = int(common_valid.sum())
    total_area_m2 = total_valid_px * pixel_area_m2

    rows: list[dict[str, Any]] = []
    for method_name, arr in [("NDVI Thresholding", ndvi_cls), ("Random Forest", rf_cls)]:
        for class_id, class_name in [(1, "Vegetation"), (0, "Non-Vegetation")]:
            px_count = int(((arr == class_id) & common_valid).sum())
            area_m2 = px_count * pixel_area_m2
            area_ha = area_m2 / 10_000.0
            area_km2 = area_m2 / 1_000_000.0
            pct = 100.0 * px_count / max(1, total_valid_px)
            rows.append(
                {
                    "method": method_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "pixel_count": px_count,
                    "total_valid_pixels": total_valid_px,
                    "area_m2": area_m2,
                    "area_ha": area_ha,
                    "area_km2": area_km2,
                    "percentage": pct,
                    "total_study_area_m2": total_area_m2,
                    "total_study_area_ha": total_area_m2 / 10_000.0,
                    "total_study_area_km2": total_area_m2 / 1_000_000.0,
                }
            )

    area_df = pd.DataFrame(rows)
    area_df.to_csv(stats_dir / "area_statistics.csv", index=False)

    # Spatial Agreement & Disagreement Map:
    # 0 = Agreement: Both Non-Vegetation
    # 1 = Agreement: Both Vegetation
    # 2 = Disagreement: NDVI Veg / RF Non-Veg
    # 3 = Disagreement: NDVI Non-Veg / RF Veg
    # 255 = NoData
    agree_arr = np.full(ndvi_cls.shape, NODATA_UINT8, dtype=np.uint8)
    agree_arr[common_valid & (ndvi_cls == 0) & (rf_cls == 0)] = 0
    agree_arr[common_valid & (ndvi_cls == 1) & (rf_cls == 1)] = 1
    agree_arr[common_valid & (ndvi_cls == 1) & (rf_cls == 0)] = 2
    agree_arr[common_valid & (ndvi_cls == 0) & (rf_cls == 1)] = 3

    if rasters_dir is not None and base_profile is not None:
        rasters_dir.mkdir(parents=True, exist_ok=True)
        prof = base_profile.copy()
        prof.update(driver="GTiff", dtype="uint8", count=1, nodata=NODATA_UINT8, compress="deflate", tiled=True)
        with rasterio.open(rasters_dir / "Spatial_Agreement_Disagreement.tif", "w", **prof) as dst:
            dst.write(agree_arr, 1)

    agree_labels = {
        0: "Agreement: Both Non-Vegetation",
        1: "Agreement: Both Vegetation",
        2: "Disagreement: NDVI Vegetation / RF Non-Vegetation",
        3: "Disagreement: NDVI Non-Vegetation / RF Vegetation",
    }
    agree_rows: list[dict[str, Any]] = []
    for code, label in agree_labels.items():
        px = int((agree_arr == code).sum())
        area_m2 = px * pixel_area_m2
        agree_rows.append(
            {
                "code": code,
                "category": label,
                "pixel_count": px,
                "area_m2": area_m2,
                "area_ha": area_m2 / 10_000.0,
                "area_km2": area_m2 / 1_000_000.0,
                "percentage": 100.0 * px / max(1, total_valid_px),
            }
        )

    agree_df = pd.DataFrame(agree_rows)
    agree_df.to_csv(stats_dir / "spatial_agreement_stats.csv", index=False)

    for _, r in area_df[area_df["class_id"] == 1].iterrows():
        LOGGER.info(
            "%s Vegetation Area: %.2f km2 (%.2f ha | %.2f%%)",
            r["method"],
            r["area_km2"],
            r["area_ha"],
            r["percentage"],
        )
    return area_df, agree_df


def vectorize_classification(
    classified: np.ndarray,
    transform: rasterio.Affine,
    crs: Any,
    out_gpkg: Path,
    method_label: str,
) -> Path:
    """
    Convert binary classification raster (0/1, NoData=255) into a dissolved
    vector GeoPackage (and GeoJSON) for GIS workflows.
    """
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    valid_mask = classified != NODATA_UINT8
    records: list[dict[str, Any]] = []
    for geom_dict, val in shapes(classified.astype(np.uint8), mask=valid_mask, transform=transform):
        cid = int(val)
        records.append(
            {
                "class_id": cid,
                "class_name": "Vegetation" if cid == 1 else "Non-Vegetation",
                "method": method_label,
                "geometry": shape(geom_dict),
            }
        )

    gdf = gpd.GeoDataFrame(records, crs=crs)
    gdf_dissolved = gdf.dissolve(by=["class_id", "class_name", "method"], as_index=False)
    gdf_dissolved["area_m2"] = gdf_dissolved.geometry.area
    gdf_dissolved["area_ha"] = gdf_dissolved["area_m2"] / 10_000.0
    gdf_dissolved["area_km2"] = gdf_dissolved["area_m2"] / 1_000_000.0
    gdf_dissolved.to_file(out_gpkg, driver="GPKG")
    LOGGER.info("Exported vectorized classification layer: %s", out_gpkg)
    return out_gpkg
