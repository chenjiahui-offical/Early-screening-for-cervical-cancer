"""
Run with the base environment
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import umap


BASE_DIR = Path("bioinformatics/batch_processing")
BEFORE_DIR = BASE_DIR / "before_processing"
AFTER_FILE = BASE_DIR / "after_processing.csv"

OUT_PNG = BASE_DIR / "batch_umap_permanova_before_after.png"
OUT_SVG = BASE_DIR / "batch_umap_permanova_before_after.svg"
OUT_JSON = BASE_DIR / "batch_umap_permanova_stats.json"
OUT_BEFORE_PNG = BASE_DIR / "batch_umap_permanova_before.png"
OUT_BEFORE_SVG = BASE_DIR / "batch_umap_permanova_before.svg"
OUT_AFTER_PNG = BASE_DIR / "batch_umap_permanova_after.png"
OUT_AFTER_SVG = BASE_DIR / "batch_umap_permanova_after.svg"

# note
BIOINFO_DIR = Path(__file__).resolve().parents[1]
if str(BIOINFO_DIR) not in sys.path:
    sys.path.insert(0, str(BIOINFO_DIR))
from plot_style_config import GLOBAL_STYLE, ACADEMIC_STYLE, EXPORT_STYLE  # noqa: E402


def build_batch_colors(n: int):
    """Use the same batch color order as the protein distribution plot."""
    pastel_colors = [
        "#F8BBD0",
        "#B3E5FC",
        "#C8E6C9",
        "#FFE0B2",
        "#D1C4E9",
        "#FFCCBC",
        "#DCEDC8",
        "#B2DFDB",
        "#F0F4C3",
        "#BBDEFB",
        "#E1BEE7",
        "#FFECB3",
    ]
    return [pastel_colors[i % len(pastel_colors)] for i in range(n)]


def canonical_sample_name(col_name: str):
    """Parse intensity-like column name to canonical sample name."""
    s = str(col_name).strip()
    low = s.lower()

    if "intensity" not in low:
        return None
    if low.startswith("lfq intensity"):
        return None

    # Keep only the segment after first "intensity".
    pos = low.find("intensity")
    tail = s[pos + len("intensity") :]
    tokens = re.split(r"[^A-Za-z0-9]+", tail)

    skip_tokens = {"", "slot", "sample", "qc", "lfq", "intensity", "i"}
    for token in tokens:
        t = token.strip()
        if not t:
            continue
        if t.lower() in skip_tokens:
            continue
        if re.fullmatch(r"[Gg]\d+", t):
            return f"Intensity_G{int(t[1:])}"
        if re.fullmatch(r"\d+", t):
            return f"Intensity_{int(t)}"
    return None


def load_before_data(before_dir: Path):
    """Read all batch files under before_processing and merge as one matrix."""
    if not before_dir.exists():
        raise FileNotFoundError(f"Directory not found: {before_dir}")

    batch_files = sorted(before_dir.glob("*.csv"))
    if not batch_files:
        raise FileNotFoundError(f"Not foundbatch file: {before_dir}")

    merged_parts = []
    sample_to_batch = {}

    for batch_file in batch_files:
        df = pd.read_csv(batch_file, index_col=0)
        df.index = df.index.astype(str)

        rename_map = {}
        for col in df.columns:
            can_name = canonical_sample_name(col)
            if can_name is not None:
                rename_map[col] = can_name

        if not rename_map:
            continue

        part = df[list(rename_map.keys())].rename(columns=rename_map)

        # Remove duplicated sample names within one file (keep first)
        if part.columns.duplicated().any():
            part = part.loc[:, ~part.columns.duplicated(keep="first")]

        for sample in part.columns:
            if sample in sample_to_batch:
                raise ValueError(
                    f"Duplicate sample name across batches: {sample}\n"
                    f"Existing batch: {sample_to_batch[sample]}, current batch: {batch_file.name}"
                )
            sample_to_batch[sample] = batch_file.stem

        merged_parts.append(part)

    if not merged_parts:
        raise ValueError("No valid sample columns detected in before_processing data.")

    before = pd.concat(merged_parts, axis=1, join="outer")
    before = before.fillna(0.0)

    return before, sample_to_batch


def load_after_data(after_file: Path):
    if not after_file.exists():
        raise FileNotFoundError(f"File not found: {after_file}")
    after = pd.read_csv(after_file, index_col=0)
    after.index = after.index.astype(str)
    return after


def zscore_features(x: np.ndarray):
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def umap_2d(x: np.ndarray, random_state=42):
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=random_state,
    )
    return reducer.fit_transform(x)


def _permanova_stat_from_d2(d2: np.ndarray, labels):
    n = d2.shape[0]
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2:
        return 0.0, 0.0, np.nan

    tri = np.triu_indices(n, k=1)
    ss_total = d2[tri].sum() / n

    ss_within = 0.0
    for g in uniq:
        idx = np.where(labels == g)[0]
        ng = len(idx)
        if ng <= 1:
            continue
        sub = d2[np.ix_(idx, idx)]
        tri_g = np.triu_indices(ng, k=1)
        ss_within += sub[tri_g].sum() / ng

    ss_between = max(ss_total - ss_within, 0.0)
    r2 = ss_between / ss_total if ss_total > 0 else 0.0

    df_between = k - 1
    df_within = n - k
    if df_between <= 0 or df_within <= 0 or ss_within <= 0:
        return r2, np.nan, np.nan

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_stat = ms_between / ms_within if ms_within > 0 else np.nan
    return r2, ss_between, f_stat


def permanova_oneway(x: np.ndarray, groups, n_perm=999, seed=42):
    d2 = squareform(pdist(x, metric="euclidean")) ** 2
    groups = np.asarray(groups)

    r2_obs, _, f_obs = _permanova_stat_from_d2(d2, groups)
    if np.isnan(f_obs):
        return r2_obs, np.nan

    rng = np.random.default_rng(seed)
    n_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(groups)
        _, _, f_perm = _permanova_stat_from_d2(d2, perm)
        if not np.isnan(f_perm) and f_perm >= f_obs:
            n_ge += 1
    pval = (n_ge + 1) / (n_perm + 1)
    return r2_obs, pval


def apply_paper_style():
    plt.rcParams["font.family"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["font.size"] = GLOBAL_STYLE["base_font_size"]
    plt.rcParams["axes.linewidth"] = GLOBAL_STYLE["axes_linewidth"]
    # note
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["mathtext.it"] = f"{GLOBAL_STYLE['font_family']}:italic"
    plt.rcParams["mathtext.bf"] = f"{GLOBAL_STYLE['font_family']}:bold"


def style_axis(ax, xlab, ylab):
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


def plot_single_panel(
    scores,
    r2,
    title,
    uniq_batches,
    batches,
    batch_display,
    batch_to_color,
    out_png: Path,
    out_svg: Path,
):
    fig, ax = plt.subplots(
        figsize=(ACADEMIC_STYLE["figure_width"], ACADEMIC_STYLE["figure_height"])
    )

    for b in uniq_batches:
        idx = [i for i, bb in enumerate(batches) if bb == b]
        ax.scatter(
            scores[idx, 0],
            scores[idx, 1],
            s=ACADEMIC_STYLE["scatter_size"],
            c=[batch_to_color[b]],
            label=batch_display[b],
            alpha=ACADEMIC_STYLE["scatter_alpha"],
            edgecolors="black",
            linewidths=ACADEMIC_STYLE["scatter_edgewidth"],
        )

    style_axis(ax, "UMAP1", "UMAP2")
    ax.set_title(
        title,
        fontweight=ACADEMIC_STYLE["title_font_weight"],
        fontsize=ACADEMIC_STYLE["title_font_size"],
    )

    # note
    stat_text = rf"$R^2_{{\mathrm{{PERMANOVA}}}} = {r2:.3f}$"

    text_kwargs = dict(
        transform=ax.transAxes,
        ha=ACADEMIC_STYLE["stat_text_ha"],
        va=ACADEMIC_STYLE["stat_text_va"],
        fontsize=ACADEMIC_STYLE["stat_text_font_size"],
    )
    if ACADEMIC_STYLE["stat_box_on"]:
        text_kwargs["bbox"] = dict(
            facecolor=EXPORT_STYLE["facecolor"],
            edgecolor="black",
            alpha=ACADEMIC_STYLE["stat_box_alpha"],
        )
    ax.text(
        ACADEMIC_STYLE["stat_text_x"],
        ACADEMIC_STYLE["stat_text_y"],
        stat_text,
        **text_kwargs,
    )

    legend = ax.legend(
        loc=ACADEMIC_STYLE["legend_loc"],
        ncol=ACADEMIC_STYLE["legend_ncol"],
        frameon=ACADEMIC_STYLE["legend_frame_on"],
        fancybox=False,
        edgecolor="none",
        fontsize=ACADEMIC_STYLE["legend_font_size"],
        framealpha=ACADEMIC_STYLE["legend_frame_alpha"],
    )
    for text in legend.get_texts():
        text.set_fontweight(ACADEMIC_STYLE["legend_font_weight"])

    plt.tight_layout()
    plt.savefig(
        out_png,
        dpi=EXPORT_STYLE["dpi"],
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.savefig(
        out_svg,
        format="svg",
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.close()


def main():
    apply_paper_style()

    before, sample_to_batch = load_before_data(BEFORE_DIR)
    after = load_after_data(AFTER_FILE)

    before_samples = set(before.columns)
    after_samples = set(after.columns)
    if before_samples != after_samples:
        missing_before = sorted(list(after_samples - before_samples))
        missing_after = sorted(list(before_samples - after_samples))
        raise ValueError(
            "before_processing and after_processing sample sets do not match.\n"
            f"Only in after_processing: {missing_before[:10]} (total{len(missing_before)})\n"
            f"Only in before_processing: {missing_after[:10]} (total{len(missing_after)})"
        )

    # Keep sample order identical to after file order.
    samples = list(after.columns)
    batches = [sample_to_batch[s] for s in samples]

    # Compare on common proteins only.
    common_proteins = sorted(set(before.index) & set(after.index))
    if len(common_proteins) == 0:
        raise ValueError("before_processing and after_processing share no proteins; comparison is unavailable.")

    before_mat = before.reindex(common_proteins).loc[:, samples].to_numpy(dtype=float)
    after_mat = after.reindex(common_proteins).loc[:, samples].to_numpy(dtype=float)

    # log transform then z-score by protein.
    x_before = zscore_features(np.log2(before_mat.T + 1.0))
    x_after = zscore_features(np.log2(after_mat.T + 1.0))

    score_b = umap_2d(x_before, random_state=42)
    score_a = umap_2d(x_after, random_state=42)

    r2_b, p_b = permanova_oneway(x_before, batches, n_perm=999, seed=42)
    r2_a, p_a = permanova_oneway(x_after, batches, n_perm=999, seed=42)

    uniq_batches = sorted(set(batches))
    batch_display = {b: f"B{i + 1}" for i, b in enumerate(uniq_batches)}
    colors = build_batch_colors(len(uniq_batches))
    batch_to_color = {b: c for b, c in zip(uniq_batches, colors)}

    plot_single_panel(
        scores=score_b,
        r2=r2_b,
        title="Before Batch Correction",
        uniq_batches=uniq_batches,
        batches=batches,
        batch_display=batch_display,
        batch_to_color=batch_to_color,
        out_png=OUT_BEFORE_PNG,
        out_svg=OUT_BEFORE_SVG,
    )

    plot_single_panel(
        scores=score_a,
        r2=r2_a,
        title="After Batch Correction",
        uniq_batches=uniq_batches,
        batches=batches,
        batch_display=batch_display,
        batch_to_color=batch_to_color,
        out_png=OUT_AFTER_PNG,
        out_svg=OUT_AFTER_SVG,
    )

    summary = {
        "n_samples": len(samples),
        "n_batches": len(uniq_batches),
        "n_common_proteins": len(common_proteins),
        "before_permanova": {"R2": float(r2_b), "p_value": None if not np.isfinite(p_b) else float(p_b)},
        "after_permanova": {"R2": float(r2_a), "p_value": None if not np.isfinite(p_a) else float(p_a)},
        "batch_display_map": {batch_display[b]: b for b in uniq_batches},
        "batch_sizes": {b: int(sum(1 for x in batches if x == b)) for b in uniq_batches},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved: {OUT_BEFORE_PNG}")
    print(f"Saved: {OUT_BEFORE_SVG}")
    print(f"Saved: {OUT_AFTER_PNG}")
    print(f"Saved: {OUT_AFTER_SVG}")
    print(f"Saved: {OUT_JSON}")
    print(
        "PERMANOVA (batch): "
        f"before R2={summary['before_permanova']['R2']:.4f}, p={summary['before_permanova']['p_value']} | "
        f"after R2={summary['after_permanova']['R2']:.4f}, p={summary['after_permanova']['p_value']}"
    )


if __name__ == "__main__":
    main()
