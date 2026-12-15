"""Unit tests for spectral index formulas, zero-denominator handling, NoData, and raster alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing import verify_raster_alignment
from spectral_indices import (
    calculate_all_indices,
    compute_evi,
    compute_ndbi,
    compute_ndvi,
    compute_ndwi,
    compute_savi,
)


def test_spectral_index_formulas_exact() -> None:
    b2 = np.array([[0.04, 0.12]], dtype=np.float32)
    b3 = np.array([[0.08, 0.18]], dtype=np.float32)
    b4 = np.array([[0.05, 0.22]], dtype=np.float32)
    b8 = np.array([[0.45, 0.28]], dtype=np.float32)
    b11 = np.array([[0.18, 0.38]], dtype=np.float32)

    ndvi = compute_ndvi(b8, b4)
    savi = compute_savi(b8, b4, l_factor=0.5)
    evi = compute_evi(b8, b4, b2)
    ndwi = compute_ndwi(b3, b8)
    ndbi = compute_ndbi(b11, b8)

    assert np.isclose(ndvi[0, 0], (0.45 - 0.05) / (0.45 + 0.05), atol=1e-5)
    assert np.isclose(savi[0, 0], ((0.45 - 0.05) / (0.45 + 0.05 + 0.5)) * 1.5, atol=1e-5)
    expected_evi0 = 2.5 * ((0.45 - 0.05) / (0.45 + 6.0 * 0.05 - 7.5 * 0.04 + 1.0))
    assert np.isclose(evi[0, 0], expected_evi0, atol=1e-5)
    assert np.isclose(ndwi[0, 0], (0.08 - 0.45) / (0.08 + 0.45), atol=1e-5)
    assert np.isclose(ndbi[0, 0], (0.18 - 0.45) / (0.18 + 0.45), atol=1e-5)


def test_zero_denominator_and_nodata_handling() -> None:
    b2 = np.array([[0.0, np.nan]], dtype=np.float32)
    b3 = np.array([[0.0, np.nan]], dtype=np.float32)
    b4 = np.array([[0.0, np.nan]], dtype=np.float32)
    b8 = np.array([[0.0, np.nan]], dtype=np.float32)
    b11 = np.array([[0.0, np.nan]], dtype=np.float32)
    b12 = np.array([[0.0, np.nan]], dtype=np.float32)

    valid_mask = np.array([[True, False]], dtype=bool)
    indices = calculate_all_indices(
        {"B2": b2, "B3": b3, "B4": b4, "B8": b8, "B11": b11, "B12": b12},
        valid_mask=valid_mask,
    )
    for name in ["NDVI", "NDWI", "NDBI"]:
        assert np.isnan(indices[name][0, 0]), f"{name} should be NaN on zero denominator"
        assert np.isnan(indices[name][0, 1]), f"{name} should be NaN on NoData pixel"
    assert indices["SAVI"][0, 0] == 0.0
    assert np.isnan(indices["SAVI"][0, 1])
    assert np.isnan(indices["EVI"][0, 1])

    # Explicit zero-denominator test for SAVI (B8 + B4 + L == 0)
    savi_zero = compute_savi(np.array([-0.25], dtype=np.float32), np.array([-0.25], dtype=np.float32), l_factor=0.5)
    assert np.isnan(savi_zero[0])


def test_raster_alignment_check(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.tif"
    aligned_path = tmp_path / "aligned.tif"
    shifted_path = tmp_path / "shifted.tif"

    data = np.ones((1, 10, 10), dtype=np.float32)
    profile = {
        "driver": "GTiff",
        "height": 10,
        "width": 10,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32644",
        "transform": from_origin(400000.0, 1450000.0, 10.0, 10.0),
    }
    with rasterio.open(ref_path, "w", **profile) as dst:
        dst.write(data)
    with rasterio.open(aligned_path, "w", **profile) as dst:
        dst.write(data)

    shifted_profile = profile.copy()
    shifted_profile["transform"] = from_origin(400010.0, 1450000.0, 10.0, 10.0)
    with rasterio.open(shifted_path, "w", **shifted_profile) as dst:
        dst.write(data)

    assert verify_raster_alignment(ref_path, aligned_path) is True
    with pytest.raises(ValueError, match="Raster misalignment"):
        verify_raster_alignment(ref_path, shifted_path)
