"""
CC vs NCC sample correlation heatmap (Spearman)
-----------------------------------
Run from the project root：
    python bioinformatics/source_data_spatial_distribution/plot_cc_ncc_sample_correlation_heatmap.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


BASE_DIR = Path("bioinformatics") / "source_data_spatial_distribution"
CC_FILE = Path("dataset") / "clean" / "CC" / "CC.csv"
NCC_FILE = Path("dataset") / "clean" / "NCC" / "NCC.xlsx"

OUT_PNG = BASE_DIR / "sample_correlation_heatmap.png"
OUT_SVG = BASE_DIR / "sample_correlation_heatmap.svg"
OUT_JSON = BASE_DIR / "sample_correlation_heatmap_stats.json"

GROUP_COLORS = {
    "CC": "#F8BBD0",
    "NCC": "#B3E5FC",
}

BIOINFO_DIR = Path(__file__).resolve().parents[1]
if str(BIOINFO_DIR) not in sys.path:
    sys.path.insert(0, str(BIOINFO_DIR))
from plot_style_config import GLOBAL_STYLE, ACADEMIC_STYLE, EXPORT_STYLE  # noqa: E402


# Manual settings: figure size in inches and export resolution
FIGURE_WIDTH = 12
FIGURE_HEIGHT = 10
EXPORT_DPI = 600


def apply_paper_style():
    plt.rcParams["font.family"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["font.size"] = GLOBAL_STYLE["base_font_size"]
    plt.rcParams["axes.linewidth"] = GLOBAL_STYLE["axes_linewidth"]


def _intensity_columns(columns):
    cols = []
    for col in columns:
        if str(col).lower().startswith("intensity_"):
            cols.append(col)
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
    mat.columns = [f"{group_name}_{col}" for col in mat.columns]
    return mat


def _build_sample_feature_matrix() -> tuple[pd.DataFrame, pd.Series]:
    cc = _load_group_matrix(CC_FILE, "CC")
    ncc = _load_group_matrix(NCC_FILE, "NCC")

    common_proteins = sorted(set(cc.index) & set(ncc.index))
    if not common_proteins:
        raise ValueError("CC and NCC share no proteins; sample correlation heatmap cannot be computed.")

    cc = cc.reindex(common_proteins)
    ncc = ncc.reindex(common_proteins)
    all_mat = pd.concat([cc, ncc], axis=1)

    x = np.log2(all_mat.T.to_numpy(dtype=float) + 1.0)
    sample_names = all_mat.columns.tolist()
    feature_df = pd.DataFrame(x, index=sample_names, columns=common_proteins)
    labels = pd.Series(
        ["CC"] * cc.shape[1] + ["NCC"] * ncc.shape[1],
        index=sample_names,
        name="Group",
    )
    return feature_df, labels


def _corr_linkage(corr_df: pd.DataFrame):
    dist = 1.0 - corr_df.to_numpy(dtype=float)
    dist = np.clip(dist, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    return linkage(condensed, method="average")


def _collect_corr_stats(corr_df: pd.DataFrame, labels: pd.Series) -> dict:
    samples = corr_df.index.tolist()
    cc_samples = [s for s in samples if labels.loc[s] == "CC"]
    ncc_samples = [s for s in samples if labels.loc[s] == "NCC"]

    def off_diag_values(sub_df: pd.DataFrame) -> list[float]:
        vals = []
        arr = sub_df.to_numpy(dtype=float)
        for i in range(arr.shape[0]):
            for j in range(i + 1, arr.shape[1]):
                vals.append(float(arr[i, j]))
        return vals

    cc_within = off_diag_values(corr_df.loc[cc_samples, cc_samples])
    ncc_within = off_diag_values(corr_df.loc[ncc_samples, ncc_samples])
    between = corr_df.loc[cc_samples, ncc_samples].to_numpy(dtype=float).ravel().tolist()

    mean_corr = corr_df.mean(axis=1) - (1.0 / corr_df.shape[0])
    mean_corr = mean_corr * (corr_df.shape[0] / (corr_df.shape[0] - 1))
    low_corr_samples = (
        pd.DataFrame(
            {
                "sample": mean_corr.index,
                "group": labels.reindex(mean_corr.index).values,
                "mean_correlation": mean_corr.values,
            }
        )
        .sort_values(["mean_correlation", "sample"], ascending=[True, True])
        .head(10)
    )

    return {
        "overall_mean_offdiag": float(
            corr_df.where(~np.eye(corr_df.shape[0], dtype=bool)).stack().mean()
        ),
        "within_group_mean": {
            "CC": float(np.mean(cc_within)),
            "NCC": float(np.mean(ncc_within)),
        },
        "within_group_median": {
            "CC": float(np.median(cc_within)),
            "NCC": float(np.median(ncc_within)),
        },
        "between_group_mean": float(np.mean(between)),
        "between_group_median": float(np.median(between)),
        "lowest_mean_correlation_samples": low_corr_samples.to_dict(orient="records"),
    }


def main():
    apply_paper_style()
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    feature_df, labels = _build_sample_feature_matrix()
    corr_df = feature_df.T.corr(method="spearman")
    corr_df = corr_df.loc[feature_df.index, feature_df.index]

    row_colors = labels.map(GROUP_COLORS)
    row_colors.name = None
    row_linkage = _corr_linkage(corr_df)

    g = sns.clustermap(
        corr_df,
        row_linkage=row_linkage,
        col_linkage=row_linkage,
        row_colors=row_colors,
        col_colors=row_colors,
        cmap="RdBu_r",
        vmin=0.0,
        vmax=1.0,
        xticklabels=False,
        yticklabels=False,
        linewidths=0.0,
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        dendrogram_ratio=(0.10, 0.10),
        colors_ratio=0.015,
        cbar_pos=(0.89, 0.30, 0.018, 0.28),
        cbar_kws={"label": "Spearman r"},
    )

    # Reserve a right-side legend/colorbar panel to keep the heatmap readable.
    g.fig.subplots_adjust(left=0.03, right=0.82, bottom=0.05, top=0.98)
    heat_right = 0.78
    if g.ax_heatmap is not None:
        heat_pos = g.ax_heatmap.get_position()
        g.ax_heatmap.set_position([heat_pos.x0, heat_pos.y0, max(0.12, heat_right - heat_pos.x0), heat_pos.height])
    if hasattr(g, "ax_col_dendrogram") and g.ax_col_dendrogram is not None:
        pos = g.ax_col_dendrogram.get_position()
        g.ax_col_dendrogram.set_position([pos.x0, pos.y0, max(0.12, heat_right - pos.x0), pos.height])
    if hasattr(g, "ax_col_colors") and g.ax_col_colors is not None:
        pos = g.ax_col_colors.get_position()
        g.ax_col_colors.set_position([pos.x0, pos.y0, max(0.12, heat_right - pos.x0), pos.height])
    if g.ax_heatmap is not None:
        g.ax_heatmap.set_title("")
        g.ax_heatmap.set_xlabel(
            "Samples",
            fontsize=ACADEMIC_STYLE["axis_title_font_size"],
            fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        )
        g.ax_heatmap.set_ylabel(
            "Samples",
            fontsize=ACADEMIC_STYLE["axis_title_font_size"],
            fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        )
        g.ax_heatmap.yaxis.set_label_position("right")
        for spine in g.ax_heatmap.spines.values():
            spine.set_linewidth(ACADEMIC_STYLE["axis_and_tick_linewidth"])
    if hasattr(g, "ax_row_colors") and g.ax_row_colors is not None:
        g.ax_row_colors.set_ylabel("")
        g.ax_row_colors.set_xlabel("")
        g.ax_row_colors.set_xticks([])
        g.ax_row_colors.set_yticks([])
        g.ax_row_colors.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
            length=0,
        )
    if hasattr(g, "ax_col_colors") and g.ax_col_colors is not None:
        g.ax_col_colors.set_ylabel("")
        g.ax_col_colors.set_xlabel("")
        g.ax_col_colors.set_xticks([])
        g.ax_col_colors.set_yticks([])
        g.ax_col_colors.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
            length=0,
        )

    if g.ax_cbar is not None:
        g.ax_cbar.tick_params(
            labelsize=ACADEMIC_STYLE["tick_label_font_size"],
            width=ACADEMIC_STYLE["axis_and_tick_linewidth"],
            length=ACADEMIC_STYLE["tick_length"],
        )
        for tick in g.ax_cbar.get_yticklabels():
            tick.set_fontweight(ACADEMIC_STYLE["tick_label_font_weight"])
        g.ax_cbar.yaxis.label.set_fontsize(ACADEMIC_STYLE["axis_title_font_size"])
        g.ax_cbar.yaxis.label.set_fontweight(ACADEMIC_STYLE["axis_title_font_weight"])

    handles = [
        Patch(facecolor=GROUP_COLORS[group], edgecolor="black", label=group)
        for group in ["CC", "NCC"]
    ]
    legend = g.fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.845, 0.86),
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
    if g.ax_cbar is not None:
        g.ax_cbar.set_position([0.86, 0.48, 0.02, 0.22])

    g.savefig(
        OUT_PNG,
        dpi=EXPORT_DPI,
        facecolor=EXPORT_STYLE["facecolor"],
    )
    g.savefig(
        OUT_SVG,
        format="svg",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.close(g.fig)

    stats = _collect_corr_stats(corr_df, labels)
    summary = {
        "method": "spearman",
        "transform": "log2(x+1)",
        "n_common_proteins": int(feature_df.shape[1]),
        "n_samples": int(feature_df.shape[0]),
        "group_sizes": labels.value_counts().sort_index().to_dict(),
        "inputs": {
            "cc_file": str(CC_FILE),
            "ncc_file": str(NCC_FILE),
        },
        "outputs": {
            "png": str(OUT_PNG),
            "svg": str(OUT_SVG),
        },
        "stats": stats,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_SVG}")
    print(f"Saved: {OUT_JSON}")
    print(f"Shared protein count: {feature_df.shape[1]}")
    print(f"Sample count: {feature_df.shape[0]}")


if __name__ == "__main__":
    main()
