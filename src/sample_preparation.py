"""
Independent Reference Sample Preparation and Spatially Blocked 70:30 Split for Project P5.

Samples are stratified across independent ESA WorldCover 10 m (v200) land-cover classes
inside homogeneous 3x3 patches and separated geographically via spatial blocks to prevent
spatial data leakage and avoid NDVI threshold circularity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter

from random_forest import PREDICTOR_COLUMNS

LOGGER = logging.getLogger(__name__)

# ESA WorldCover 10 m class mapping:
# Vegetation (Class 1): 10=Tree cover, 20=Shrubland, 30=Grassland, 40=Cropland,
#                       90=Herbaceous wetland, 95=Mangroves
# Non-Vegetation (Class 0): 50=Built-up, 60=Bare/sparse, 80=Permanent water bodies
VEG_WC_CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    90: "Herbaceous wetland",
    95: "Mangroves",
}
NONVEG_WC_CLASSES = {
    50: "Built-up",
    60: "Bare / sparse",
    80: "Permanent water bodies",
}


def _homogeneous_patch_mask(wc_arr: np.ndarray, target_code: int) -> np.ndarray:
    """Return True where all pixels in a 3x3 window match `target_code`."""
    binary = (wc_arr == target_code).astype(np.float32)
    # Using exact 3x3 mean == 1.0 avoids boundary edge-mixing pixels
    win_mean = uniform_filter(binary, size=3, mode="constant", cval=0.0)
    return win_mean > 0.999


def prepare_reference_samples(
    worldcover_tif: Path,
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    transform: rasterio.Affine,
    crs: Any,
    samples_dir: Path,
    samples_per_class: int = 450,
    block_size_m: float = 2000.0,
    dev_ratio: float = 0.70,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate geographically distributed, independent reference samples from ESA WorldCover 10m,
    extract all 11 predictors, and perform a spatially blocked 70:30 dev/test split.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    with rasterio.open(worldcover_tif) as wc_src:
        wc_arr = wc_src.read(1)
        if wc_arr.shape != valid_mask.shape:
            raise ValueError(
                f"WorldCover shape {wc_arr.shape} does not match Sentinel-2 shape {valid_mask.shape}."
            )

    all_layers = {**bands, **indices}
    predictor_valid = valid_mask.copy()
    for col in PREDICTOR_COLUMNS:
        predictor_valid &= np.isfinite(all_layers[col])

    height, width = valid_mask.shape
    rows_grid, cols_grid = np.indices((height, width))
    xs = transform.c + (cols_grid + 0.5) * transform.a
    ys = transform.f + (rows_grid + 0.5) * transform.e

    # Assign 2 km x 2 km spatial blocks for spatial separation between dev & test sets
    minx = float(xs.min())
    miny = float(ys.min())
    block_x = np.floor((xs - minx) / block_size_m).astype(int)
    block_y = np.floor((ys - miny) / block_size_m).astype(int)
    block_ids = block_x * 1000 + block_y

    # Proportional quota allocation per ESA WorldCover stratum (reflecting Chennai's landscape)
    # Ensure diverse representation across dense trees, shrubs/grass, crops/wetlands, built-up, bare soil, and water
    stratum_quotas: list[tuple[int, int, str, int]] = [
        # (wc_code, class_id, wc_name, target_count)
        (10, 1, "Tree cover", 200),
        (20, 1, "Shrubland", 60),
        (30, 1, "Grassland", 80),
        (40, 1, "Cropland", 60),
        (90, 1, "Herbaceous wetland", 40),
        (95, 1, "Mangroves", 10),
        (50, 0, "Built-up", 250),
        (60, 0, "Bare / sparse", 100),
        (80, 0, "Permanent water bodies", 100),
    ]

    sampled_records: list[dict[str, Any]] = []
    # Minimum spacing in pixels (~80 m) to prevent adjacent duplicate sampling
    occupied = np.zeros((height, width), dtype=bool)
    min_spacing_px = 8

    for wc_code, class_id, wc_name, quota in stratum_quotas:
        homog_mask = _homogeneous_patch_mask(wc_arr, wc_code) & predictor_valid
        cand_rows, cand_cols = np.where(homog_mask)
        if cand_rows.size == 0:
            LOGGER.warning("No homogeneous pixels found for WorldCover class %d (%s)", wc_code, wc_name)
            continue

        perm = rng.permutation(cand_rows.size)
        taken = 0
        for idx in perm:
            r = int(cand_rows[idx])
            c = int(cand_cols[idx])
            r0, r1 = max(0, r - min_spacing_px), min(height, r + min_spacing_px + 1)
            c0, c1 = max(0, c - min_spacing_px), min(width, c + min_spacing_px + 1)
            if occupied[r0:r1, c0:c1].any():
                continue
            occupied[r, c] = True
            rec: dict[str, Any] = {
                "row": r,
                "col": c,
                "x_utm": float(xs[r, c]),
                "y_utm": float(ys[r, c]),
                "block_id": int(block_ids[r, c]),
                "wc_code": int(wc_code),
                "wc_label": wc_name,
                "class_id": int(class_id),
                "class_name": "Vegetation" if class_id == 1 else "Non-Vegetation",
            }
            for col in PREDICTOR_COLUMNS:
                rec[col] = float(all_layers[col][r, c])
            sampled_records.append(rec)
            taken += 1
            if taken >= quota:
                break

        LOGGER.info("Sampled %d/%d points for WorldCover %d (%s, class=%d)", taken, quota, wc_code, wc_name, class_id)

    df = pd.DataFrame(sampled_records)
    if df.empty:
        raise RuntimeError("Failed to sample any reference points from ESA WorldCover.")

    # Balance or verify class counts
    veg_count = int((df["class_id"] == 1).sum())
    nonveg_count = int((df["class_id"] == 0).sum())
    LOGGER.info("Total independent samples collected: %d (Vegetation=%d, Non-Vegetation=%d)", len(df), veg_count, nonveg_count)

    # Spatial block 70:30 split: assign entire spatial blocks to either 'dev' or 'test'
    # so test blocks never overlap geographically with dev blocks, while keeping class balance ~70:30.
    block_stats = (
        df.groupby("block_id")
        .agg(total=("class_id", "count"), veg=("class_id", "sum"))
        .reset_index()
    )
    block_stats["nonveg"] = block_stats["total"] - block_stats["veg"]

    # Deterministic spatial checkerboard + greedy refinement for exact ~70:30 split per class
    shuffled_blocks = block_stats.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    target_test_veg = int(round((1.0 - dev_ratio) * veg_count))
    target_test_nonveg = int(round((1.0 - dev_ratio) * nonveg_count))

    test_blocks: set[int] = set()
    cur_veg, cur_nonveg = 0, 0
    for _, brow in shuffled_blocks.iterrows():
        bid = int(brow["block_id"])
        bv = int(brow["veg"])
        bn = int(brow["nonveg"])
        if cur_veg + bv <= target_test_veg + 8 and cur_nonveg + bn <= target_test_nonveg + 8:
            if (cur_veg < target_test_veg) or (cur_nonveg < target_test_nonveg):
                test_blocks.add(bid)
                cur_veg += bv
                cur_nonveg += bn

    df["split"] = np.where(df["block_id"].isin(test_blocks), "test", "dev")
    df.insert(0, "sample_id", np.arange(1, len(df) + 1))

    # Add WGS84 lon/lat coordinates for cartography & GIS export
    gdf_utm = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["x_utm"], df["y_utm"]),
        crs=crs,
    )
    gdf_wgs84 = gdf_utm.to_crs("EPSG:4326")
    df["longitude"] = gdf_wgs84.geometry.x.to_numpy()
    df["latitude"] = gdf_wgs84.geometry.y.to_numpy()
    gdf_utm["longitude"] = df["longitude"]
    gdf_utm["latitude"] = df["latitude"]

    dev_df = df[df["split"] == "dev"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    df.to_csv(samples_dir / "reference_samples_all.csv", index=False)
    dev_df.to_csv(samples_dir / "development_samples_70pct.csv", index=False)
    test_df.to_csv(samples_dir / "testing_samples_30pct.csv", index=False)
    gdf_utm.to_file(samples_dir / "reference_samples.geojson", driver="GeoJSON")

    LOGGER.info(
        "Spatial block split complete | Dev=%d (Veg=%d, NonVeg=%d, blocks=%d) | Test=%d (Veg=%d, NonVeg=%d, blocks=%d)",
        len(dev_df),
        int((dev_df["class_id"] == 1).sum()),
        int((dev_df["class_id"] == 0).sum()),
        dev_df["block_id"].nunique(),
        len(test_df),
        int((test_df["class_id"] == 1).sum()),
        int((test_df["class_id"] == 0).sum()),
        test_df["block_id"].nunique(),
    )
    return df, dev_df, test_df
