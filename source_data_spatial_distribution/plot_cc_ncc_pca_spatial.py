"""
CC vs NCC source_data_spatial_distribution（PCA）
--------------------------------
Run from the project root：
    python bioinformatics/source_data_spatial_distribution/plot_cc_ncc_pca_spatial.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA


BASE_DIR = Path("bioinformatics") / "source_data_spatial_distribution"
CC_FILE = Path("dataset") / "clean" / "CC" / "CC.csv"
NCC_FILE = Path("dataset") / "clean" / "NCC" / "NCC.xlsx"

OUT_PNG = BASE_DIR / "cc_ncc_pca_spatial.png"
OUT_SVG = BASE_DIR / "cc_ncc_pca_spatial.svg"
OUT_JSON = BASE_DIR / "cc_ncc_pca_spatial_stats.json"

# Fit ellipse=true (enabled by default)
FIT_ELLIPSE = True

# Macaron color palette
MACARON_COLORS = {
    "CC": "#F8BBD0",   # pastel pink
    "NCC": "#B3E5FC",  # pastel blue
}


BIOINFO_DIR = Path(__file__).resolve().parents[1]
if str(BIOINFO_DIR) not in sys.path:
    sys.path.insert(0, str(BIOINFO_DIR))
from plot_style_config import GLOBAL_STYLE, ACADEMIC_STYLE, EXPORT_STYLE  # noqa: E402


def apply_paper_style():
    plt.rcParams["font.family"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["font.size"] = GLOBAL_STYLE["base_font_size"]
    plt.rcParams["axes.linewidth"] = GLOBAL_STYLE["axes_linewidth"]


def style_axis(ax, xlab: str, ylab: str):
    ax.set_xlabel(
        xlab,
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
    )
    ax.set_ylabel(
        ylab,
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
    )
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=ACADEMIC_STYLE["tick_label_font_size"],
        width=ACADEMIC_STYLE["axis_and_tick_linewidth"],
        length=ACADEMIC_STYLE["tick_length"],
    )
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight(ACADEMIC_STYLE["tick_label_font_weight"])
    ax.grid(
        True,
        alpha=ACADEMIC_STYLE["grid_alpha"],
        linestyle=ACADEMIC_STYLE["grid_linestyle"],
        linewidth=ACADEMIC_STYLE["grid_linewidth"],
    )
    for spine in ax.spines.values():
        spine.set_linewidth(ACADEMIC_STYLE["axis_and_tick_linewidth"])


def _intensity_columns(columns):
    cols = []
    for c in columns:
        low = str(c).lower()
        if low.startswith("intensity_"):
            cols.append(c)
    return cols


def _load_group_matrix(file_path: Path, group_name: str) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    elif file_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    if "Protein IDs" in df.columns:
        df = df.set_index("Protein IDs")
    else:
        df = df.set_index(df.columns[0])

    intensity_cols = _intensity_columns(df.columns)
    if not intensity_cols:
        raise ValueError(f"{file_path} No Intensity_ sample columns detected")

    mat = df[intensity_cols].copy()
    mat.index = mat.index.astype(str)
    mat = mat[~mat.index.duplicated(keep="first")]

    for col in mat.columns:
        mat[col] = pd.to_numeric(mat[col], errors="coerce")
    mat = mat.fillna(0.0)

    # Avoid duplicate CC/NCC sample column names
    mat.columns = [f"{group_name}_{c}" for c in mat.columns]
    return mat


def _zscore_features(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def _add_ellipse(ax, pts2d: np.ndarray, color: str, n_std: float = 2.0):
    if pts2d.shape[0] < 3:
        return
    cov = np.cov(pts2d, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    if eigvals[0] <= 0 or eigvals[1] <= 0:
        return

    center = pts2d.mean(axis=0)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width = 2.0 * n_std * np.sqrt(eigvals[0])
    height = 2.0 * n_std * np.sqrt(eigvals[1])
    ell = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.25,
        linewidth=ACADEMIC_STYLE.get("legend_frame_linewidth", 1.0),
        zorder=1,
    )
    ax.add_patch(ell)


def main():
    apply_paper_style()
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    cc = _load_group_matrix(CC_FILE, "CC")
    ncc = _load_group_matrix(NCC_FILE, "NCC")

    common_proteins = sorted(set(cc.index) & set(ncc.index))
    if len(common_proteins) == 0:
        raise ValueError("CC and NCC share no proteins; PCA cannot be performed.")

    cc = cc.reindex(common_proteins)
    ncc = ncc.reindex(common_proteins)
    all_mat = pd.concat([cc, ncc], axis=1)

    x = np.log2(all_mat.T.to_numpy(dtype=float) + 1.0)
    x = _zscore_features(x)

    labels = np.array(
        ["CC"] * cc.shape[1] + ["NCC"] * ncc.shape[1],
        dtype=object,
    )

    pca = PCA(n_components=2)
    scores = pca.fit_transform(x)
    evr = pca.explained_variance_ratio_

    fig, ax = plt.subplots(
        figsize=(ACADEMIC_STYLE["figure_width"], ACADEMIC_STYLE["figure_height"])
    )

    for group in ["CC", "NCC"]:
        idx = np.where(labels == group)[0]
        pts = scores[idx]
        color = MACARON_COLORS[group]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=ACADEMIC_STYLE["scatter_size"],
            c=[color],
            label=group,
            alpha=ACADEMIC_STYLE["scatter_alpha"],
            edgecolors=ACADEMIC_STYLE["scatter_edgecolor"],
            linewidths=ACADEMIC_STYLE["scatter_edgewidth"],
            zorder=2,
        )
        if FIT_ELLIPSE:
            _add_ellipse(ax, pts, color, n_std=2.0)

    style_axis(ax, f"PC1 ({evr[0] * 100:.2f}%)", f"PC2 ({evr[1] * 100:.2f}%)")
    ax.set_title(
        "PCA Spatial Partition",
        fontweight=ACADEMIC_STYLE["title_font_weight"],
        fontsize=ACADEMIC_STYLE["title_font_size"],
    )

    legend = ax.legend(
        loc="lower left",
        ncol=ACADEMIC_STYLE["legend_ncol"],
        frameon=ACADEMIC_STYLE["legend_frame_on"],
        fancybox=False,
        edgecolor=ACADEMIC_STYLE.get("legend_edgecolor", "black"),
        fontsize=ACADEMIC_STYLE["legend_font_size"],
        framealpha=ACADEMIC_STYLE["legend_frame_alpha"],
    )
    if legend.get_frame() is not None:
        legend.get_frame().set_linewidth(ACADEMIC_STYLE.get("legend_frame_linewidth", 1.0))
    for text in legend.get_texts():
        text.set_fontweight(ACADEMIC_STYLE["legend_font_weight"])

    plt.tight_layout()
    plt.savefig(
        OUT_PNG,
        dpi=EXPORT_STYLE["dpi"],
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.savefig(
        OUT_SVG,
        format="svg",
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.close()

    summary = {
        "fit_ellipse": FIT_ELLIPSE,
        "n_common_proteins": int(len(common_proteins)),
        "n_samples": int(len(labels)),
        "group_sizes": {
            "CC": int(np.sum(labels == "CC")),
            "NCC": int(np.sum(labels == "NCC")),
        },
        "explained_variance_ratio": {
            "PC1": float(evr[0]),
            "PC2": float(evr[1]),
        },
        "inputs": {
            "cc_file": str(CC_FILE),
            "ncc_file": str(NCC_FILE),
        },
        "outputs": {
            "png": str(OUT_PNG),
            "svg": str(OUT_SVG),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_SVG}")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
