"""Generate a clean publication-grade methodology flowchart for Project P5."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str, tc: str = "#0f172a") -> None:
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y + 0.012, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc, zorder=4)
    ax.text(x, y - 0.014, subtitle, ha="center", va="center", fontsize=8.0, color=tc, alpha=0.9, zorder=4)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", lw=1.4, color="#334155"),
        zorder=2,
    )


def generate_methodology_flowchart(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 9.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.01, 1.0)
    ax.axis("off")

    _box(ax, 0.5, 0.93, 0.72, 0.068, "1. Sentinel-2 Level-2A Satellite Data Acquisition", "Chennai AOI | Jan–Mar 2025 | Bands B2, B3, B4, B8, B11, B12", "#e0f2fe", "#0284c7")
    _arrow(ax, 0.5, 0.896, 0.5, 0.858)
    _box(ax, 0.5, 0.822, 0.72, 0.068, "2. Satellite Image Preprocessing & Alignment", "SCL Cloud/Shadow Masking, Harm. Scaling [0–1], 10 m EPSG:32644 Grid, Median Composite", "#f1f5f9", "#475569")
    _arrow(ax, 0.5, 0.788, 0.5, 0.750)
    _box(ax, 0.5, 0.714, 0.72, 0.068, "3. Spectral Indices & Independent Reference Sampling", "NDVI, SAVI (L=0.5), EVI, NDWI, NDBI | ESA WorldCover 10m Spatial-Block 70:30 Split", "#fef3c7", "#d97706")

    # Branching arrows
    ax.plot([0.5, 0.5], [0.680, 0.655], color="#334155", lw=1.4)
    ax.plot([0.27, 0.73], [0.655, 0.655], color="#334155", lw=1.4)
    _arrow(ax, 0.27, 0.655, 0.27, 0.625)
    _arrow(ax, 0.73, 0.655, 0.73, 0.625)

    # Left branch: Method 1 NDVI
    _box(ax, 0.27, 0.588, 0.39, 0.068, "Method 1: NDVI Thresholding", "Histogram & Distribution Analysis", "#92400e", "#78350f", tc="white")
    _arrow(ax, 0.27, 0.554, 0.27, 0.520)
    _box(ax, 0.27, 0.483, 0.39, 0.068, "Candidate Threshold Sensitivity", "0.10 – 0.40 on 70% Dev Samples (F1 / Bal. Acc.)", "#fffbeb", "#b45309")
    _arrow(ax, 0.27, 0.449, 0.27, 0.415)
    _box(ax, 0.27, 0.378, 0.39, 0.068, "NDVI_Threshold_Classification.tif", "Class 1 (Veg), Class 0 (Non-Veg), 255 (NoData)", "#fffbeb", "#b45309")

    # Right branch: Method 2 RF
    _box(ax, 0.73, 0.588, 0.39, 0.068, "Method 2: Random Forest ML", "11 Predictors (6 Bands + 5 Indices)", "#065f46", "#064e3b", tc="white")
    _arrow(ax, 0.73, 0.554, 0.73, 0.520)
    _box(ax, 0.73, 0.483, 0.39, 0.068, "Spatial-Block CV & RF Training", "70% Dev Set | 100+ Trees | MDI & PFI Importance", "#ecfdf5", "#047857")
    _arrow(ax, 0.73, 0.449, 0.73, 0.415)
    _box(ax, 0.73, 0.378, 0.39, 0.068, "Vegetation_RF_Classification.tif", "Chunked Pixel Prediction + Joblib Model", "#ecfdf5", "#047857")

    # Merge arrows
    ax.plot([0.27, 0.27], [0.344, 0.315], color="#334155", lw=1.4)
    ax.plot([0.73, 0.73], [0.344, 0.315], color="#334155", lw=1.4)
    ax.plot([0.27, 0.73], [0.315, 0.315], color="#334155", lw=1.4)
    _arrow(ax, 0.5, 0.315, 0.5, 0.288)

    _box(ax, 0.5, 0.252, 0.72, 0.068, "4. Independent Accuracy Assessment (Same 30% Test Set)", "Confusion Matrix, OA, Precision, Recall, F1, Balanced Accuracy, Cohen's Kappa", "#ede9fe", "#6d28d9")
    _arrow(ax, 0.5, 0.218, 0.5, 0.184)
    _box(ax, 0.5, 0.148, 0.72, 0.068, "5. Area Analysis, Spatial Agreement & Vectorization", "Area (m2, ha, km2, %), Spatial Disagreement Map, GPKG Polygons, Runtime", "#dcfce7", "#15803d")
    _arrow(ax, 0.5, 0.114, 0.5, 0.080)
    _box(ax, 0.5, 0.045, 0.72, 0.064, "6. Final Academic Deliverables", "18 Cartographic Maps/Charts, Executed Notebook, DOCX/PDF Report, PPTX Deck", "#e2e8f0", "#334155")

    ax.set_title("Integrated Comparative Workflow for Project P5 — Chennai, Tamil Nadu", fontsize=13.5, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print("Created:", generate_methodology_flowchart(root / "outputs" / "graphs" / "00_methodology_flowchart.png"))
