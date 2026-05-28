"""
Step 3: plot differential protein heatmap only
Input:
- bioinformatics/differential_protein_analysis/DE_proteins.csv
- bioinformatics/raw_data/CC.csv
- bioinformatics/raw_data/NCC.csv
Outputs:
- bioinformatics/differential_protein_analysis/DE_heatmap.png
- bioinformatics/differential_protein_analysis/DE_heatmap.svg
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

if "." not in sys.path:
    sys.path.insert(0, ".")
if "bioinformatics" not in sys.path:
    sys.path.insert(0, "bioinformatics")
if "bioinformatics/differential_protein_analysis" not in sys.path:
    sys.path.insert(0, "bioinformatics/differential_protein_analysis")

from de_utils import (  # noqa: E402
    find_log2fc_col,
    load_human_intersection_merged_data,
    parse_groups_from_log2fc_col,
)
from plot_style_config import ACADEMIC_STYLE, EXPORT_STYLE, GLOBAL_STYLE  # noqa: E402


IN_DE_CSV = Path("bioinformatics/differential_protein_analysis/DE_proteins.csv")
HUMAN_DATA_PATH = Path("bioinformatics/raw_data")
OUT_PNG = Path("bioinformatics/differential_protein_analysis/DE_heatmap.png")
OUT_SVG = Path("bioinformatics/differential_protein_analysis/DE_heatmap.svg")

FDR_THRESHOLD = 0.05
LOG2FC_THRESHOLD = 1.0

FIGURE_WIDTH = 18
FIGURE_HEIGHT = 7.5
EXPORT_DPI = EXPORT_STYLE["dpi"]
HEATMAP_ZSCORE_CLIP = 2.5

GROUP_COLORS = {
    "CC": "#F8BBD0",
    "NCC": "#B3E5FC",
}


def apply_style():
    plt.rcParams["font.family"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["font.size"] = GLOBAL_STYLE["base_font_size"]
    plt.rcParams["axes.linewidth"] = GLOBAL_STYLE["axes_linewidth"]


def style_main_axis(ax):
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=ACADEMIC_STYLE["tick_label_font_size"],
        width=ACADEMIC_STYLE["axis_and_tick_linewidth"],
        length=ACADEMIC_STYLE["tick_length"],
    )
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight(ACADEMIC_STYLE["tick_label_font_weight"])
    for s in ax.spines.values():
        s.set_linewidth(ACADEMIC_STYLE["axis_and_tick_linewidth"])


def zscore_by_protein(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply sample-wise z-score per protein for relative expression visualization.
    Input:samples x proteins
    """
    mu = df.mean(axis=0)
    sd = df.std(axis=0, ddof=0)
    sd = sd.replace(0, 1.0)
    out = (df - mu) / sd
    return out.clip(-HEATMAP_ZSCORE_CLIP, HEATMAP_ZSCORE_CLIP)


def main():
    if not IN_DE_CSV.exists():
        raise FileNotFoundError(f"Input file not found: {IN_DE_CSV}")

    de_df = pd.read_csv(IN_DE_CSV)
    log2fc_col = find_log2fc_col(de_df)
    group_a, group_b = parse_groups_from_log2fc_col(log2fc_col)

    # note
    sig = de_df[
        (de_df["FDR"] < FDR_THRESHOLD)
        & (np.abs(de_df[log2fc_col]) >= LOG2FC_THRESHOLD)
    ].copy()
    if len(sig) == 0:
        raise ValueError("No differential proteins pass the threshold; adjust thresholds and retry.")

    sig["abs_log2FC"] = np.abs(sig[log2fc_col])
    sig = sig.sort_values(["FDR", "abs_log2FC"], ascending=[True, False]).copy()
    de_proteins = sig["Protein_ID"].astype(str).tolist()

    # note
    merged_data, df_labels, _ = load_human_intersection_merged_data(HUMAN_DATA_PATH)
    merged_data.index = merged_data.index.astype(str)
    # note
    df_labels = df_labels[df_labels["Label"].isin([group_a, group_b])].copy()
    if df_labels.empty:
        raise ValueError(f"Not found {group_a}/{group_b} sample labels.")

    # note
    label_order = [group_a, group_b]
    df_labels["Label"] = pd.Categorical(df_labels["Label"], categories=label_order, ordered=True)
    df_labels = df_labels.sort_values(["Label", "Sample"]).reset_index(drop=True)

    samples = [s for s in df_labels["Sample"].tolist() if s in merged_data.columns]
    if len(samples) == 0:
        raise ValueError("No usable sample columns found in merged_data.")

    # note
    mat = merged_data.reindex(de_proteins).loc[:, samples].to_numpy(dtype=float)
    mat = np.log2(mat + 1.0)
    heatmap_df = pd.DataFrame(mat.T, index=samples, columns=de_proteins)
    display_df = zscore_by_protein(heatmap_df)

    # note
    uniq_labels = sorted(df_labels["Label"].unique().tolist())
    group_color_map = {
        lab: GROUP_COLORS.get(lab, "#999999")
        for i, lab in enumerate(uniq_labels)
    }
    sample_to_label = dict(zip(df_labels["Sample"], df_labels["Label"]))
    row_colors = pd.Series(heatmap_df.index, index=heatmap_df.index).map(
        lambda s: group_color_map.get(sample_to_label.get(s, ""), "#999999")
    )
    row_colors.name = None

    apply_style()

    # note
    g = sns.clustermap(
        display_df,
        metric="correlation",
        method="average",
        cmap="RdBu_r",
        center=0.0,
        vmin=-HEATMAP_ZSCORE_CLIP,
        vmax=HEATMAP_ZSCORE_CLIP,
        standard_scale=None,
        row_colors=row_colors,
        row_cluster=True,
        col_cluster=True,
        xticklabels=False,
        yticklabels=False,
        linewidths=0.0,
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        dendrogram_ratio=(0.08, 0.10),
        colors_ratio=0.012,
        cbar_pos=(0.89, 0.30, 0.018, 0.28),
        cbar_kws={"label": "Z-score"},
    )
    # note
    g.fig.subplots_adjust(left=0.03, right=0.82, bottom=0.09, top=0.98)
    heat_right = 0.79
    if g.ax_heatmap is not None:
        p = g.ax_heatmap.get_position()
        g.ax_heatmap.set_position([p.x0, p.y0, max(0.12, heat_right - p.x0), p.height])
    if hasattr(g, "ax_col_dendrogram") and g.ax_col_dendrogram is not None:
        p = g.ax_col_dendrogram.get_position()
        g.ax_col_dendrogram.set_position([p.x0, p.y0, max(0.12, heat_right - p.x0), p.height])
    if hasattr(g, "ax_col_colors") and g.ax_col_colors is not None:
        p = g.ax_col_colors.get_position()
        g.ax_col_colors.set_position([p.x0, p.y0, max(0.12, heat_right - p.x0), p.height])

    # note
    g.ax_heatmap.set_title("")
    g.ax_heatmap.set_xlabel(
        "Proteins",
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
    )
    g.ax_heatmap.set_ylabel(
        "Samples",
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
    )
    g.ax_heatmap.yaxis.set_label_position("right")
    style_main_axis(g.ax_heatmap)
    if hasattr(g, "ax_row_dendrogram") and g.ax_row_dendrogram is not None:
        for spine in g.ax_row_dendrogram.spines.values():
            spine.set_visible(False)
    if hasattr(g, "ax_col_dendrogram") and g.ax_col_dendrogram is not None:
        for spine in g.ax_col_dendrogram.spines.values():
            spine.set_visible(False)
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

    # note
    handles = [
        Patch(facecolor=group_color_map[name], edgecolor="black", label=name)
        for name in uniq_labels
    ]
    legend = g.fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.845, 0.86),
        bbox_transform=g.fig.transFigure,
        ncol=1,
        frameon=ACADEMIC_STYLE["legend_frame_on"],
        fancybox=False,
        edgecolor=ACADEMIC_STYLE.get("legend_edgecolor", "black"),
        fontsize=ACADEMIC_STYLE["legend_font_size"],
        framealpha=ACADEMIC_STYLE["legend_frame_alpha"],
    )
    if legend.get_frame() is not None:
        legend.get_frame().set_linewidth(ACADEMIC_STYLE.get("legend_frame_linewidth", 1.0))
    for t in legend.get_texts():
        t.set_fontweight(ACADEMIC_STYLE["legend_font_weight"])
    if legend.get_title() is not None:
        legend.get_title().set_fontweight(ACADEMIC_STYLE["legend_font_weight"])

    # note
    if g.ax_cbar is not None:
        g.ax_cbar.set_position([0.86, 0.45, 0.022, 0.24])
        g.ax_cbar.tick_params(
            labelsize=ACADEMIC_STYLE["tick_label_font_size"],
            width=ACADEMIC_STYLE["axis_and_tick_linewidth"],
            length=ACADEMIC_STYLE["tick_length"],
        )
        for t in g.ax_cbar.get_yticklabels():
            t.set_fontweight(ACADEMIC_STYLE["tick_label_font_weight"])
        g.ax_cbar.yaxis.label.set_fontsize(ACADEMIC_STYLE["axis_title_font_size"])
        g.ax_cbar.yaxis.label.set_fontweight(ACADEMIC_STYLE["axis_title_font_weight"])

    g.savefig(OUT_PNG, dpi=EXPORT_DPI, facecolor=EXPORT_STYLE["facecolor"])
    g.savefig(OUT_SVG, format="svg", facecolor=EXPORT_STYLE["facecolor"])
    plt.close(g.fig)

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_SVG}")
    print(f"Differential protein count: {len(de_proteins)}")
    print(f"Samples: {len(samples)}")


if __name__ == "__main__":
    main()
