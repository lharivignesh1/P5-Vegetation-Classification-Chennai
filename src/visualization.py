"""
Cartographic Map Generation and Statistical Visualization for Project P5.

Produces high-resolution (300 DPI) maps with legends, titles, metric scale bars,
north arrows, and coordinate annotations, plus analytical charts and confusion matrices.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

LOGGER = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def _add_north_arrow(ax: plt.Axes, x_frac: float = 0.94, y_frac: float = 0.92) -> None:
    """Draw a clean cartographic North arrow in axes-fraction coordinates."""
    ax.annotate(
        "N",
        xy=(x_frac, y_frac),
        xytext=(x_frac, y_frac - 0.085),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111827",
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#111827", mutation_scale=16),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        zorder=10,
    )


def _add_scale_bar(ax: plt.Axes, extent: tuple[float, float, float, float], length_km: float = 5.0) -> None:
    """Draw a metric scale bar on a UTM axes (units in meters)."""
    xmin, xmax, ymin, ymax = extent
    bar_m = length_km * 1000.0
    x_start = xmin + 0.05 * (xmax - xmin)
    y_pos = ymin + 0.045 * (ymax - ymin)
    h = 0.012 * (ymax - ymin)

    # Background halo box
    pad_x = 0.012 * (xmax - xmin)
    pad_y = 0.015 * (ymax - ymin)
    ax.add_patch(
        Rectangle(
            (x_start - pad_x, y_pos - pad_y),
            bar_m + 2 * pad_x,
            h + 3.2 * pad_y,
            facecolor="white",
            edgecolor="#cbd5e1",
            alpha=0.85,
            lw=0.7,
            zorder=9,
        )
    )
    # Alternating black/white segments
    half = bar_m / 2.0
    ax.add_patch(Rectangle((x_start, y_pos), half, h, facecolor="#111827", edgecolor="#111827", lw=0.8, zorder=10))
    ax.add_patch(Rectangle((x_start + half, y_pos), half, h, facecolor="white", edgecolor="#111827", lw=0.8, zorder=10))
    ax.text(x_start, y_pos + 1.4 * h, "0", ha="center", va="bottom", fontsize=8, fontweight="bold", zorder=10)
    ax.text(
        x_start + half,
        y_pos + 1.4 * h,
        f"{length_km / 2:.1f}",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        zorder=10,
    )
    ax.text(
        x_start + bar_m,
        y_pos + 1.4 * h,
        f"{length_km:.0f} km",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        zorder=10,
    )


def _format_utm_axes(ax: plt.Axes, extent: tuple[float, float, float, float]) -> None:
    """Format UTM Zone 44N coordinates cleanly in km/m labels."""
    xmin, xmax, ymin, ymax = extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(round(x / 1000))} km E"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(round(y / 1000))} km N"))
    ax.tick_params(axis="both", labelsize=8)
    ax.set_xlabel("UTM Zone 44N Easting (WGS 84)", fontsize=9)
    ax.set_ylabel("UTM Zone 44N Northing (WGS 84)", fontsize=9)
    ax.grid(color="#94a3b8", linestyle=":", linewidth=0.5, alpha=0.45)


def _raster_extent(transform: rasterio.Affine, shape: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = shape
    xmin = transform.c
    ymax = transform.f
    xmax = xmin + w * transform.a
    ymin = ymax + h * transform.e
    # Add subtle East/North padding so North arrow & legends never crowd the Chennai coastline
    pad_x = 0.06 * (xmax - xmin)
    pad_y = 0.04 * (ymax - ymin)
    return (xmin - pad_x * 0.6, xmax + pad_x * 1.4, ymin - pad_y * 1.2, ymax + pad_y)


def _stretch_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """2%-98% percentile contrast stretch into RGBA uint8 (transparent outside valid_mask)."""
    h, w = r.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for ch_idx, arr in enumerate((r, g, b)):
        vals = arr[valid_mask & np.isfinite(arr)]
        lo, hi = np.percentile(vals, (2.0, 98.0))
        scaled = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        rgba[:, :, ch_idx] = np.where(valid_mask, scaled, 1.0)
    rgba[:, :, 3] = np.where(valid_mask, 1.0, 0.0)
    return rgba


def plot_study_area_map(
    boundary_geojson: Path,
    tn_geojson: Path | None,
    crs_utm: Any,
    out_path: Path,
) -> Path:
    """1. Generate Chennai study area location map with Tamil Nadu context inset."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chennai_wgs = gpd.read_file(boundary_geojson).to_crs("EPSG:4326")
    chennai_utm = chennai_wgs.to_crs(crs_utm)
    area_km2 = float(chennai_utm.geometry.area.iloc[0] / 1e6)

    fig = plt.figure(figsize=(11, 7.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.18)

    # Left panel: Tamil Nadu regional context
    ax_ctx = fig.add_subplot(gs[0, 0])
    if tn_geojson is not None and tn_geojson.exists():
        tn_wgs = gpd.read_file(tn_geojson).to_crs("EPSG:4326")
        tn_wgs.plot(ax=ax_ctx, facecolor="#e2e8f0", edgecolor="#475569", linewidth=1.0)
    chennai_wgs.plot(ax=ax_ctx, facecolor="#dc2626", edgecolor="#7f1d1d", linewidth=1.2)
    # Use UTM centroid reprojected to WGS84 to avoid geographic centroid warning
    c_utm = chennai_utm.geometry.centroid
    c_wgs = gpd.GeoSeries(c_utm, crs=crs_utm).to_crs("EPSG:4326").iloc[0]
    cx, cy = float(c_wgs.x), float(c_wgs.y)
    ax_ctx.annotate(
        "Chennai\n(Study Area)",
        xy=(cx, cy),
        xytext=(cx - 2.3, cy + 0.1),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dc2626", lw=0.8),
    )
    ax_ctx.set_title("Regional Context: Tamil Nadu, India", fontsize=11)
    ax_ctx.set_xlabel("Longitude (°E)", fontsize=9)
    ax_ctx.set_ylabel("Latitude (°N)", fontsize=9)
    ax_ctx.grid(linestyle=":", alpha=0.5)
    _add_north_arrow(ax_ctx, 0.12, 0.92)

    # Right panel: Detailed Chennai AOI in UTM 44N
    ax_aoi = fig.add_subplot(gs[0, 1])
    chennai_utm.plot(ax=ax_aoi, facecolor="#bbf7d0", edgecolor="#14532d", linewidth=1.8, alpha=0.75)
    minx, miny, maxx, maxy = chennai_utm.total_bounds
    pad_x = 0.10 * (maxx - minx)
    pad_y = 0.08 * (maxy - miny)
    extent = (minx - pad_x, maxx + pad_x, miny - pad_y, maxy + pad_y)
    _format_utm_axes(ax_aoi, extent)
    _add_scale_bar(ax_aoi, extent, length_km=4.0)
    _add_north_arrow(ax_aoi, 0.91, 0.16)
    ax_aoi.set_title("Study Area: Chennai District, Tamil Nadu", fontsize=11)

    # Landmark markers with non-overlapping text offsets (dx_m, dy_m, ha)
    landmarks = [
        ("Guindy Nat. Park", 80.2337, 13.0053, -600, -1100, "right"),
        ("Pallikaranai Marsh", 80.2116, 12.9416, 450, 200, "left"),
        ("Adyar Estuary", 80.2735, 13.0124, 450, 300, "left"),
        ("Ambattur Lake", 80.1492, 13.1145, 450, 300, "left"),
        ("Ennore Creek", 80.3194, 13.2130, -500, -900, "right"),
    ]
    lm_gdf = gpd.GeoDataFrame(
        landmarks,
        columns=["label", "lon", "lat", "dx", "dy", "ha"],
        geometry=gpd.points_from_xy([x[1] for x in landmarks], [x[2] for x in landmarks]),
        crs="EPSG:4326",
    ).to_crs(crs_utm)
    ax_aoi.scatter(lm_gdf.geometry.x, lm_gdf.geometry.y, s=38, c="#1e3a8a", marker="o", zorder=8, edgecolors="white")
    for _, row in lm_gdf.iterrows():
        ax_aoi.text(
            row.geometry.x + row["dx"],
            row.geometry.y + row["dy"],
            row["label"],
            fontsize=8,
            fontweight="bold",
            ha=row["ha"],
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80),
            zorder=9,
        )

    legend_handles = [
        Patch(facecolor="#bbf7d0", edgecolor="#14532d", lw=1.5, label=f"Chennai Study Area ({area_km2:.1f} km²)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1e3a8a", markersize=7, label="Key Urban/Ecological Landmarks"),
    ]
    ax_aoi.legend(handles=legend_handles, loc="upper left", fontsize=8.2, framealpha=0.94)

    fig.suptitle(
        "Project P5 Study Area Location Map — Chennai, Tamil Nadu, India",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_composite_map(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    valid_mask: np.ndarray,
    transform: rasterio.Affine,
    boundary_utm: gpd.GeoDataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
) -> Path:
    """2 & 3. Render True-Colour (B4-B3-B2) or False-Colour (B8-B4-B3) Sentinel-2 composite."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_extent = (
        transform.c,
        transform.c + r.shape[1] * transform.a,
        transform.f + r.shape[0] * transform.e,
        transform.f,
    )
    extent = _raster_extent(transform, r.shape)
    rgba = _stretch_rgb(r, g, b, valid_mask)

    fig, ax = plt.subplots(figsize=(9.0, 8.8))
    ax.set_facecolor("#f8fafc")
    ax.imshow(rgba, extent=raw_extent, origin="upper")
    boundary_utm.boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.3)
    _format_utm_axes(ax, extent)
    _add_scale_bar(ax, extent, length_km=4.0)
    _add_north_arrow(ax, 0.91, 0.14)
    ax.set_title(f"{title}\n{subtitle}", pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_spectral_index_map(
    arr: np.ndarray,
    transform: rasterio.Affine,
    boundary_utm: gpd.GeoDataFrame,
    title: str,
    colorbar_label: str,
    cmap: str,
    vmin: float,
    vmax: float,
    out_path: Path,
) -> Path:
    """4–8. Render individual spectral index thematic map (NDVI, SAVI, EVI, NDWI, NDBI)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_extent = (
        transform.c,
        transform.c + arr.shape[1] * transform.a,
        transform.f + arr.shape[0] * transform.e,
        transform.f,
    )
    extent = _raster_extent(transform, arr.shape)
    masked = np.ma.masked_invalid(arr)

    fig, ax = plt.subplots(figsize=(9.2, 8.8))
    ax.set_facecolor("#f8fafc")
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#f8fafc", alpha=0.0)
    im = ax.imshow(masked, extent=raw_extent, origin="upper", cmap=cmap_obj, vmin=vmin, vmax=vmax)
    boundary_utm.boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.2)
    _format_utm_axes(ax, extent)
    _add_scale_bar(ax, extent, length_km=4.0)
    _add_north_arrow(ax, 0.91, 0.14)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.03, shrink=0.82)
    cbar.set_label(colorbar_label, fontsize=10, fontweight="bold")
    ax.set_title(title, pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_ndvi_histogram(
    ndvi_arr: np.ndarray,
    samples_df: pd.DataFrame,
    selected_threshold: float,
    ndvi_stats: dict[str, float],
    out_path: Path,
) -> Path:
    """9. Plot raster NDVI distribution and reference class NDVI histograms with threshold line."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid_ndvi = ndvi_arr[np.isfinite(ndvi_arr)]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Left: All valid Chennai raster pixels
    ax0 = axes[0]
    ax0.hist(valid_ndvi, bins=70, range=(-0.4, 0.9), color="#64748b", alpha=0.8, edgecolor="white", linewidth=0.4)
    ax0.axvline(selected_threshold, color="#dc2626", linestyle="--", linewidth=2.0, label=f"Selected Threshold = {selected_threshold:.2f}")
    ax0.axvline(ndvi_stats["mean"], color="#0284c7", linestyle=":", linewidth=1.8, label=f"Mean = {ndvi_stats['mean']:.3f}")
    ax0.axvline(ndvi_stats["median"], color="#16a34a", linestyle="-.", linewidth=1.8, label=f"Median = {ndvi_stats['median']:.3f}")
    ax0.set_title("Study Area NDVI Distribution (All Valid Pixels)")
    ax0.set_xlabel("NDVI Value")
    ax0.set_ylabel("Pixel Frequency")
    ax0.legend(fontsize=8.5)
    ax0.grid(alpha=0.25)

    # Right: Reference sample NDVI by class
    ax1 = axes[1]
    nonveg_vals = samples_df.loc[samples_df["class_id"] == 0, "NDVI"].to_numpy()
    veg_vals = samples_df.loc[samples_df["class_id"] == 1, "NDVI"].to_numpy()
    ax1.hist(nonveg_vals, bins=30, range=(-0.4, 0.9), color="#b45309", alpha=0.6, label="Non-Vegetation Samples", density=True)
    ax1.hist(veg_vals, bins=30, range=(-0.4, 0.9), color="#15803d", alpha=0.6, label="Vegetation Samples", density=True)
    ax1.axvline(selected_threshold, color="#dc2626", linestyle="--", linewidth=2.2, label=f"Selected Threshold = {selected_threshold:.2f}")
    ax1.set_title("Reference Sample NDVI Distribution by Class")
    ax1.set_xlabel("NDVI Value")
    ax1.set_ylabel("Probability Density")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    fig.suptitle("Chennai Sentinel-2 NDVI Histogram and Threshold Selection Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_ndvi_threshold_sensitivity(sens_df: pd.DataFrame, selected_threshold: float, out_path: Path) -> Path:
    """10. Plot Precision, Recall, F1-score, and Balanced Accuracy across candidate thresholds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = sens_df["threshold"]
    ax.plot(x, sens_df["vegetation_precision"], marker="o", lw=2.0, label="Vegetation Precision", color="#0284c7")
    ax.plot(x, sens_df["vegetation_recall"], marker="s", lw=2.0, label="Vegetation Recall", color="#ea580c")
    ax.plot(x, sens_df["vegetation_f1"], marker="^", lw=2.5, label="Vegetation F1-Score", color="#16a34a")
    ax.plot(x, sens_df["balanced_accuracy"], marker="d", lw=2.0, linestyle="--", label="Balanced Accuracy", color="#7c3aed")
    ax.axvline(selected_threshold, color="#dc2626", linestyle=":", lw=2.0, label=f"Optimal Threshold ({selected_threshold:.2f})")
    ax.set_title("NDVI Threshold Sensitivity Analysis (Development Samples)")
    ax.set_xlabel("Candidate NDVI Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.4, 1.02)
    ax.set_xticks(x)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_classification_map(
    cls_arr: np.ndarray,
    transform: rasterio.Affine,
    boundary_utm: gpd.GeoDataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
) -> Path:
    """11 & 12. Plot binary Vegetation (1) / Non-Vegetation (0) classification map."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_extent = (
        transform.c,
        transform.c + cls_arr.shape[1] * transform.a,
        transform.f + cls_arr.shape[0] * transform.e,
        transform.f,
    )
    extent = _raster_extent(transform, cls_arr.shape)

    disp = np.where(cls_arr == 255, np.nan, cls_arr.astype(float))
    cmap = ListedColormap(["#d6c7a9", "#1b7837"])
    cmap.set_bad(color="#f8fafc", alpha=0.0)

    fig, ax = plt.subplots(figsize=(9.0, 8.8))
    ax.set_facecolor("#f8fafc")
    ax.imshow(np.ma.masked_invalid(disp), extent=raw_extent, origin="upper", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    boundary_utm.boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.2)
    _format_utm_axes(ax, extent)
    _add_scale_bar(ax, extent, length_km=4.0)
    _add_north_arrow(ax, 0.91, 0.14)

    valid = cls_arr != 255
    veg_pct = 100.0 * float(((cls_arr == 1) & valid).sum()) / max(1, int(valid.sum()))
    nonveg_pct = 100.0 - veg_pct
    legend_handles = [
        Patch(facecolor="#1b7837", edgecolor="#0f172a", lw=0.6, label=f"Class 1: Vegetation ({veg_pct:.1f}%)"),
        Patch(facecolor="#d6c7a9", edgecolor="#0f172a", lw=0.6, label=f"Class 0: Non-Vegetation ({nonveg_pct:.1f}%)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.8, framealpha=0.95, title="Land-Cover Class")
    ax.set_title(f"{title}\n{subtitle}", pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_reference_samples_map(
    samples_df: pd.DataFrame,
    boundary_utm: gpd.GeoDataFrame,
    transform: rasterio.Affine,
    shape_hw: tuple[int, int],
    out_path: Path,
) -> Path:
    """13. Plot spatial distribution of development (70%) and testing (30%) samples."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extent = _raster_extent(transform, shape_hw)

    fig, ax = plt.subplots(figsize=(9.2, 8.8))
    boundary_utm.plot(ax=ax, facecolor="#f1f5f9", edgecolor="#0f172a", linewidth=1.3)

    groups = [
        ("dev", 1, "#15803d", "o", "Dev — Veg (70%)"),
        ("dev", 0, "#b45309", "o", "Dev — Non-Veg (70%)"),
        ("test", 1, "#00d084", "^", "Test — Veg (30%)"),
        ("test", 0, "#dc2626", "^", "Test — Non-Veg (30%)"),
    ]
    for split_name, cid, color, marker, label in groups:
        sub = samples_df[(samples_df["split"] == split_name) & (samples_df["class_id"] == cid)]
        ax.scatter(
            sub["x_utm"],
            sub["y_utm"],
            c=color,
            marker=marker,
            s=28 if split_name == "dev" else 38,
            edgecolors="#0f172a",
            linewidths=0.45,
            alpha=0.88,
            label=f"{label} (n={len(sub)})",
            zorder=6,
        )

    _format_utm_axes(ax, extent)
    _add_scale_bar(ax, extent, length_km=4.0)
    _add_north_arrow(ax, 0.91, 0.14)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95, title="Spatially Blocked Split")
    ax.set_title("Reference Sample Distribution Map (ESA WorldCover 2021 Stratified)\nChennai, Tamil Nadu | Spatially Blocked 70:30 Split | EPSG:32644", pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_confusion_matrices(cms: dict[str, np.ndarray], comp_df: pd.DataFrame, out_path: Path) -> Path:
    """14. Plot side-by-side Confusion Matrix heatmaps for NDVI Thresholding and Random Forest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    primary_methods = [m for m in ["NDVI Thresholding", "Random Forest (11 predictors)"] if m in cms]
    fig, axes = plt.subplots(1, len(primary_methods), figsize=(11.2, 4.9))
    if len(primary_methods) == 1:
        axes = [axes]

    labels = ["Non-Vegetation (0)", "Vegetation (1)"]
    for ax, mname in zip(axes, primary_methods):
        cm = cms[mname]
        row = comp_df[comp_df["method"] == mname].iloc[0]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, int(cm.max())))
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = 100.0 * val / max(1, int(cm.sum()))
                color = "white" if val > cm.max() * 0.55 else "#0f172a"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Class", fontweight="bold")
        ax.set_ylabel("Reference Class", fontweight="bold")
        ax.set_title(
            f"{mname}\nOA = {row['overall_accuracy_pct']:.2f}% | Veg F1 = {row['vegetation_f1']:.3f} | κ = {row['cohens_kappa']:.3f}",
            fontsize=11,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrices (Agreement with Held-Out ESA WorldCover 2021 Samples)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_accuracy_comparison(comp_df: pd.DataFrame, out_path: Path) -> Path:
    """15. Plot grouped bar chart comparing accuracy metrics across evaluated methods."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("overall_accuracy", "Overall\nAccuracy"),
        ("vegetation_precision", "Vegetation\nPrecision"),
        ("vegetation_recall", "Vegetation\nRecall"),
        ("vegetation_f1", "Vegetation\nF1-Score"),
        ("balanced_accuracy", "Balanced\nAccuracy"),
        ("cohens_kappa", "Cohen's\nKappa"),
    ]
    sub_df = comp_df[comp_df["method"].isin(["NDVI Thresholding", "Random Forest (11 predictors)"])].copy()
    if len(sub_df) < 2:
        sub_df = comp_df.copy()

    x = np.arange(len(metrics))
    width = 0.34
    colors = ["#0284c7", "#15803d", "#7c3aed"]

    fig, ax = plt.subplots(figsize=(11.0, 5.5))
    for i, (_, row) in enumerate(sub_df.iterrows()):
        vals = [float(row[col]) for col, _ in metrics]
        offset = (i - (len(sub_df) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=row["method"], color=colors[i % len(colors)], edgecolor="#0f172a", lw=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Metric Score (0 – 1)", fontweight="bold")
    ax.set_title("Comparative Agreement Assessment: NDVI Thresholding vs. Random Forest\n(Evaluated on Spatially Held-Out ESA WorldCover 2021 Reference Samples)", pad=12)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=9.5, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> Path:
    """16. Plot Mean Decrease in Impurity (MDI) and Permutation Feature Importance (PFI)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))

    mdi_sorted = imp_df.sort_values("mdi_importance", ascending=True)
    axes[0].barh(mdi_sorted["feature"], mdi_sorted["mdi_importance"], color="#0284c7", edgecolor="#0f172a", lw=0.5)
    for idx, val in enumerate(mdi_sorted["mdi_importance"]):
        axes[0].text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)
    axes[0].set_title("Mean Decrease in Impurity (MDI)")
    axes[0].set_xlabel("Gini Importance Score")
    axes[0].set_xlim(0, float(mdi_sorted["mdi_importance"].max()) * 1.18)
    axes[0].grid(axis="x", alpha=0.25)

    pfi_sorted = imp_df.sort_values("pfi_importance_mean", ascending=True)
    axes[1].barh(
        pfi_sorted["feature"],
        pfi_sorted["pfi_importance_mean"],
        xerr=pfi_sorted["pfi_importance_std"],
        color="#15803d",
        edgecolor="#0f172a",
        lw=0.5,
        capsize=3,
    )
    for idx, (val, std) in enumerate(zip(pfi_sorted["pfi_importance_mean"], pfi_sorted["pfi_importance_std"])):
        axes[1].text(max(0.0, val) + std + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)
    axes[1].set_title("Permutation Feature Importance (PFI on Test Set)")
    axes[1].set_xlabel("Mean Drop in Balanced Accuracy (±1 SD)")
    axes[1].set_xlim(min(0.0, float(pfi_sorted["pfi_importance_mean"].min()) - 0.01), float((pfi_sorted["pfi_importance_mean"] + pfi_sorted["pfi_importance_std"]).max()) * 1.25)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Random Forest Predictor Importance Analysis (11 Spectral Bands & Indices)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_vegetation_area_comparison(area_df: pd.DataFrame, out_path: Path) -> Path:
    """17. Plot Vegetation vs Non-Vegetation area (km2 and %) comparison between methods."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    methods = ["NDVI Thresholding", "Random Forest"]
    veg_km2 = [float(area_df[(area_df["method"] == m) & (area_df["class_id"] == 1)]["area_km2"].iloc[0]) for m in methods]
    nonveg_km2 = [float(area_df[(area_df["method"] == m) & (area_df["class_id"] == 0)]["area_km2"].iloc[0]) for m in methods]
    veg_pct = [float(area_df[(area_df["method"] == m) & (area_df["class_id"] == 1)]["percentage"].iloc[0]) for m in methods]
    nonveg_pct = [float(area_df[(area_df["method"] == m) & (area_df["class_id"] == 0)]["percentage"].iloc[0]) for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    x = np.arange(len(methods))
    w = 0.34

    b1 = axes[0].bar(x - w / 2, veg_km2, width=w, color="#1b7837", edgecolor="#0f172a", label="Vegetation")
    b2 = axes[0].bar(x + w / 2, nonveg_km2, width=w, color="#d6c7a9", edgecolor="#0f172a", label="Non-Vegetation")
    for bar, v in zip(b1, veg_km2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.2f} km²", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, v in zip(b2, nonveg_km2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.2f} km²", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Area (km²)", fontweight="bold")
    axes[0].set_ylim(0, max(max(veg_km2), max(nonveg_km2)) * 1.28)
    axes[0].set_title("Absolute Area Comparison (km²)")
    axes[0].legend(loc="upper center", ncol=2, fontsize=9, framealpha=0.95)
    axes[0].grid(axis="y", alpha=0.3)

    # Stacked 100% percentage bar
    axes[1].bar(x, veg_pct, width=0.45, color="#1b7837", edgecolor="#0f172a", label="Vegetation (%)")
    axes[1].bar(x, nonveg_pct, bottom=veg_pct, width=0.45, color="#d6c7a9", edgecolor="#0f172a", label="Non-Vegetation (%)")
    for idx in range(len(methods)):
        axes[1].text(idx, veg_pct[idx] / 2, f"{veg_pct[idx]:.1f}%", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        axes[1].text(idx, veg_pct[idx] + nonveg_pct[idx] / 2, f"{nonveg_pct[idx]:.1f}%", ha="center", va="center", color="#0f172a", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Percentage of Study Area (%)", fontweight="bold")
    axes[1].set_ylim(0, 122)
    axes[1].set_title("Proportional Land-Cover Share (%)")
    axes[1].legend(loc="upper center", ncol=2, fontsize=9, framealpha=0.95)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Vegetation vs. Non-Vegetation Area Estimation — Chennai, Tamil Nadu", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def plot_spatial_agreement_map(
    ndvi_cls: np.ndarray,
    rf_cls: np.ndarray,
    agree_df: pd.DataFrame,
    transform: rasterio.Affine,
    boundary_utm: gpd.GeoDataFrame,
    out_path: Path,
) -> Path:
    """18. Plot spatial agreement and disagreement map between NDVI Thresholding and Random Forest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_extent = (
        transform.c,
        transform.c + ndvi_cls.shape[1] * transform.a,
        transform.f + ndvi_cls.shape[0] * transform.e,
        transform.f,
    )
    extent = _raster_extent(transform, ndvi_cls.shape)
    valid = (ndvi_cls != 255) & (rf_cls != 255)

    code_arr = np.full(ndvi_cls.shape, np.nan, dtype=float)
    code_arr[valid & (ndvi_cls == 0) & (rf_cls == 0)] = 0.0
    code_arr[valid & (ndvi_cls == 1) & (rf_cls == 1)] = 1.0
    code_arr[valid & (ndvi_cls == 1) & (rf_cls == 0)] = 2.0
    code_arr[valid & (ndvi_cls == 0) & (rf_cls == 1)] = 3.0

    cmap = ListedColormap(["#e5e7eb", "#15803d", "#f97316", "#7c3aed"])
    cmap.set_bad(color="#f8fafc", alpha=0.0)

    fig, ax = plt.subplots(figsize=(9.2, 8.8))
    ax.set_facecolor("#f8fafc")
    ax.imshow(np.ma.masked_invalid(code_arr), extent=raw_extent, origin="upper", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    boundary_utm.boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.2)
    _format_utm_axes(ax, extent)
    _add_scale_bar(ax, extent, length_km=4.0)
    _add_north_arrow(ax, 0.91, 0.14)

    pct_map = dict(zip(agree_df["code"], agree_df["percentage"]))
    legend_handles = [
        Patch(facecolor="#e5e7eb", edgecolor="#0f172a", lw=0.6, label=f"Agree: Non-Veg ({pct_map.get(0, 0):.1f}%)"),
        Patch(facecolor="#15803d", edgecolor="#0f172a", lw=0.6, label=f"Agree: Veg ({pct_map.get(1, 0):.1f}%)"),
        Patch(facecolor="#f97316", edgecolor="#0f172a", lw=0.6, label=f"NDVI Veg / RF Non-Veg ({pct_map.get(2, 0):.1f}%)"),
        Patch(facecolor="#7c3aed", edgecolor="#0f172a", lw=0.6, label=f"NDVI Non-Veg / RF Veg ({pct_map.get(3, 0):.1f}%)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.6, framealpha=0.95, title="Spatial Agreement Matrix")
    ax.set_title("Spatial Agreement & Disagreement Map: NDVI Thresholding vs. Random Forest\nChennai, Tamil Nadu | Sentinel-2 L2A (Jan–Mar 2025, 10 m, EPSG:32644)", pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", out_path.name)
    return out_path


def generate_all_visualizations(
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    ndvi_cls: np.ndarray,
    rf_cls: np.ndarray,
    ndvi_stats: dict[str, float],
    sens_df: pd.DataFrame,
    selected_threshold: float,
    samples_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    cms: dict[str, np.ndarray],
    imp_df: pd.DataFrame,
    area_df: pd.DataFrame,
    agree_df: pd.DataFrame,
    boundary_geojson: Path,
    tn_geojson: Path | None,
    base_profile: dict[str, Any],
    maps_dir: Path,
    graphs_dir: Path,
) -> dict[str, Path]:
    """Generate and export all 18 maps and statistical graphs required by Project P5."""
    transform = base_profile["transform"]
    crs = base_profile["crs"]
    boundary_utm = gpd.read_file(boundary_geojson).to_crs(crs)

    outputs: dict[str, Path] = {}
    outputs["study_area_map"] = plot_study_area_map(
        boundary_geojson, tn_geojson, crs, maps_dir / "01_chennai_study_area_map.png"
    )
    outputs["true_colour"] = plot_composite_map(
        bands["B4"],
        bands["B3"],
        bands["B2"],
        valid_mask,
        transform,
        boundary_utm,
        "Sentinel-2 True-Colour Composite (RGB: B4, B3, B2)",
        "Chennai, Tamil Nadu | Jan–Mar 2025 Median Composite (10 m)",
        maps_dir / "02_true_colour_composite.png",
    )
    outputs["false_colour"] = plot_composite_map(
        bands["B8"],
        bands["B4"],
        bands["B3"],
        valid_mask,
        transform,
        boundary_utm,
        "Sentinel-2 False-Colour Composite (RGB: B8, B4, B3)",
        "Vegetation in Red, Urban in Cyan/Grey, Water in Dark Blue/Black",
        maps_dir / "03_false_colour_composite.png",
    )

    index_specs = [
        ("NDVI", "04_ndvi_map.png", "Normalized Difference Vegetation Index (NDVI) — Chennai", "NDVI = (B8 - B4) / (B8 + B4)", "RdYlGn", -0.25, 0.75),
        ("SAVI", "05_savi_map.png", "Soil Adjusted Vegetation Index (SAVI, L = 0.5) — Chennai", "SAVI", "YlGn", -0.20, 0.65),
        ("EVI", "06_evi_map.png", "Enhanced Vegetation Index (EVI) — Chennai", "EVI", "YlGn", -0.15, 0.65),
        ("NDWI", "07_ndwi_map.png", "Normalized Difference Water Index (NDWI) — Chennai", "NDWI = (B3 - B8) / (B3 + B8)", "RdYlBu", -0.55, 0.55),
        ("NDBI", "08_ndbi_map.png", "Normalized Difference Built-up Index (NDBI) — Chennai", "NDBI = (B11 - B8) / (B11 + B8)", "RdYlBu_r", -0.50, 0.35),
    ]
    for key, fname, title, clabel, cmap, vmin, vmax in index_specs:
        outputs[key.lower()] = plot_spectral_index_map(
            indices[key], transform, boundary_utm, title, clabel, cmap, vmin, vmax, maps_dir / fname
        )

    outputs["ndvi_histogram"] = plot_ndvi_histogram(
        indices["NDVI"], samples_df, selected_threshold, ndvi_stats, graphs_dir / "09_ndvi_histogram.png"
    )
    outputs["ndvi_sensitivity"] = plot_ndvi_threshold_sensitivity(
        sens_df, selected_threshold, graphs_dir / "10_ndvi_threshold_sensitivity.png"
    )
    outputs["ndvi_classification_map"] = plot_classification_map(
        ndvi_cls,
        transform,
        boundary_utm,
        "Method 1: NDVI Threshold Vegetation Classification Map",
        f"Rule: NDVI > {selected_threshold:.2f} (Chennai, Tamil Nadu, 10 m)",
        maps_dir / "11_ndvi_classification_map.png",
    )
    outputs["rf_classification_map"] = plot_classification_map(
        rf_cls,
        transform,
        boundary_utm,
        "Method 2: Random Forest Vegetation Classification Map",
        "11 Predictors (B2–B12 + NDVI, SAVI, EVI, NDWI, NDBI) | 10 m",
        maps_dir / "12_rf_classification_map.png",
    )
    outputs["reference_samples_map"] = plot_reference_samples_map(
        samples_df, boundary_utm, transform, valid_mask.shape, maps_dir / "13_reference_samples_map.png"
    )
    outputs["confusion_matrices"] = plot_confusion_matrices(
        cms, comp_df, graphs_dir / "14_confusion_matrices.png"
    )
    outputs["accuracy_comparison"] = plot_accuracy_comparison(
        comp_df, graphs_dir / "15_accuracy_comparison.png"
    )
    outputs["feature_importance"] = plot_feature_importance(
        imp_df, graphs_dir / "16_feature_importance.png"
    )
    outputs["area_comparison"] = plot_vegetation_area_comparison(
        area_df, graphs_dir / "17_vegetation_area_comparison.png"
    )
    outputs["spatial_agreement_map"] = plot_spatial_agreement_map(
        ndvi_cls, rf_cls, agree_df, transform, boundary_utm, maps_dir / "18_spatial_agreement_map.png"
    )

    return outputs


def replot_from_disk(project_root: Path) -> dict[str, Path]:
    """Regenerate all 18 maps & graphs directly from saved raster and CSV outputs."""
    from preprocessing import load_and_preprocess_satellite
    from sklearn.metrics import confusion_matrix

    data_dir = project_root / "data"
    out_dir = project_root / "outputs"
    rasters_dir = out_dir / "rasters"
    stats_dir = out_dir / "statistics"

    bands, valid_mask, base_profile, _ = load_and_preprocess_satellite(
        data_dir / "satellite" / "Chennai_Sentinel2_L2A_Median_10m.tif",
        data_dir / "boundaries" / "chennai_boundary.geojson",
    )
    indices = {}
    for name in ["NDVI", "SAVI", "EVI", "NDWI", "NDBI"]:
        with rasterio.open(rasters_dir / f"{name}.tif") as src:
            indices[name] = src.read(1)
    with rasterio.open(rasters_dir / "NDVI_Threshold_Classification.tif") as src:
        ndvi_cls = src.read(1)
    with rasterio.open(rasters_dir / "Vegetation_RF_Classification.tif") as src:
        rf_cls = src.read(1)

    ndvi_stats = pd.read_csv(stats_dir / "ndvi_distribution_stats.csv").iloc[0].to_dict()
    sens_df = pd.read_csv(stats_dir / "ndvi_threshold_sensitivity.csv")
    selected_threshold = float(pd.read_csv(stats_dir / "selected_ndvi_threshold.csv").iloc[0]["selected_threshold"])
    samples_df = pd.read_csv(data_dir / "samples" / "reference_samples_all.csv")
    comp_df = pd.read_csv(stats_dir / "comparative_accuracy.csv")
    cm_df = pd.read_csv(stats_dir / "confusion_matrices.csv")
    cms = {
        r["method"]: np.array(
            [
                [r["actual_nonveg_pred_nonveg"], r["actual_nonveg_pred_veg"]],
                [r["actual_veg_pred_nonveg"], r["actual_veg_pred_veg"]],
            ],
            dtype=int,
        )
        for _, r in cm_df.iterrows()
    }
    imp_df = pd.read_csv(stats_dir / "feature_importance.csv")
    area_df = pd.read_csv(stats_dir / "area_statistics.csv")
    agree_df = pd.read_csv(stats_dir / "spatial_agreement_stats.csv")
    tn_geo = data_dir / "boundaries" / "tamil_nadu_boundary.geojson"

    return generate_all_visualizations(
        bands=bands,
        indices=indices,
        valid_mask=valid_mask,
        ndvi_cls=ndvi_cls,
        rf_cls=rf_cls,
        ndvi_stats=ndvi_stats,
        sens_df=sens_df,
        selected_threshold=selected_threshold,
        samples_df=samples_df,
        comp_df=comp_df,
        cms=cms,
        imp_df=imp_df,
        area_df=area_df,
        agree_df=agree_df,
        boundary_geojson=data_dir / "boundaries" / "chennai_boundary.geojson",
        tn_geojson=tn_geo if tn_geo.exists() else None,
        base_profile=base_profile,
        maps_dir=out_dir / "maps",
        graphs_dir=out_dir / "graphs",
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    replot_from_disk(Path(__file__).resolve().parents[1])
