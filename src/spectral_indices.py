"""
Spectral index computation and GeoTIFF export for Project P5.

Implements NDVI, SAVI (L=0.5), EVI, NDWI, and NDBI with explicit zero-denominator
and NoData protection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

LOGGER = logging.getLogger(__name__)

INDEX_NAMES = ["NDVI", "SAVI", "EVI", "NDWI", "NDBI"]


def safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
    valid_mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Element-wise division assigning NaN where denominator is near-zero or inputs invalid."""
    num = np.asarray(numerator, dtype=np.float32)
    den = np.asarray(denominator, dtype=np.float32)
    mask = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    if valid_mask is not None:
        mask = mask & valid_mask
    out = np.full(num.shape, np.nan, dtype=np.float32)
    np.divide(num, den, out=out, where=mask)
    return out


def compute_ndvi(b8_nir: np.ndarray, b4_red: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Difference Vegetation Index: (B8 - B4) / (B8 + B4)."""
    return safe_divide(b8_nir - b4_red, b8_nir + b4_red, valid_mask=valid_mask)


def compute_savi(
    b8_nir: np.ndarray,
    b4_red: np.ndarray,
    l_factor: float = 0.5,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Soil Adjusted Vegetation Index: ((B8 - B4) / (B8 + B4 + L)) * (1 + L)."""
    return safe_divide((b8_nir - b4_red) * (1.0 + l_factor), b8_nir + b4_red + l_factor, valid_mask=valid_mask)


def compute_evi(
    b8_nir: np.ndarray,
    b4_red: np.ndarray,
    b2_blue: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Enhanced Vegetation Index: 2.5 * ((B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1))."""
    denom = b8_nir + 6.0 * b4_red - 7.5 * b2_blue + 1.0
    evi = safe_divide(2.5 * (b8_nir - b4_red), denom, valid_mask=valid_mask)
    # Guard extreme unphysical spikes caused by bright specular noise on water/glint
    evi = np.where(np.isfinite(evi), np.clip(evi, -1.5, 1.5), np.nan).astype(np.float32)
    return evi


def compute_ndwi(b3_green: np.ndarray, b8_nir: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """McFeeters Normalized Difference Water Index: (B3 - B8) / (B3 + B8)."""
    return safe_divide(b3_green - b8_nir, b3_green + b8_nir, valid_mask=valid_mask)


def compute_ndbi(b11_swir1: np.ndarray, b8_nir: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Normalized Difference Built-up Index: (B11 - B8) / (B11 + B8)."""
    return safe_divide(b11_swir1 - b8_nir, b11_swir1 + b8_nir, valid_mask=valid_mask)


def calculate_all_indices(
    bands: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    soil_factor_l: float = 0.5,
) -> dict[str, np.ndarray]:
    """Compute all 5 spectral indices (NDVI, SAVI, EVI, NDWI, NDBI) over valid pixels."""
    indices = {
        "NDVI": compute_ndvi(bands["B8"], bands["B4"], valid_mask=valid_mask),
        "SAVI": compute_savi(bands["B8"], bands["B4"], l_factor=soil_factor_l, valid_mask=valid_mask),
        "EVI": compute_evi(bands["B8"], bands["B4"], bands["B2"], valid_mask=valid_mask),
        "NDWI": compute_ndwi(bands["B3"], bands["B8"], valid_mask=valid_mask),
        "NDBI": compute_ndbi(bands["B11"], bands["B8"], valid_mask=valid_mask),
    }
    return indices


def export_spectral_indices(
    indices: dict[str, np.ndarray],
    base_profile: dict[str, Any],
    rasters_dir: Path,
    stats_dir: Path,
) -> tuple[dict[str, Path], pd.DataFrame]:
    """Save each spectral index as an aligned float32 GeoTIFF and export summary statistics."""
    rasters_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    out_paths: dict[str, Path] = {}
    summary_rows: list[dict[str, Any]] = []

    profile = base_profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate", tiled=True)

    for name, arr in indices.items():
        out_path = rasters_dir / f"{name}.tif"
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(arr.astype(np.float32), 1)
            dst.set_band_description(1, name)
        out_paths[name] = out_path

        valid_vals = arr[np.isfinite(arr)]
        summary_rows.append(
            {
                "index": name,
                "valid_pixels": int(valid_vals.size),
                "min": float(np.min(valid_vals)),
                "max": float(np.max(valid_vals)),
                "mean": float(np.mean(valid_vals)),
                "median": float(np.median(valid_vals)),
                "std": float(np.std(valid_vals)),
                "p05": float(np.percentile(valid_vals, 5)),
                "p95": float(np.percentile(valid_vals, 95)),
            }
        )
        LOGGER.info(
            "Exported %s.tif | mean=%.4f median=%.4f std=%.4f range=[%.4f, %.4f]",
            name,
            summary_rows[-1]["mean"],
            summary_rows[-1]["median"],
            summary_rows[-1]["std"],
            summary_rows[-1]["min"],
            summary_rows[-1]["max"],
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(stats_dir / "spectral_indices_summary.csv", index=False)
    return out_paths, summary_df
