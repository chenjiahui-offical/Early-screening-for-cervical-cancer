#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Plot a Top15 x Top15 triangular heatmap based on SHAP approximate_interactions for all samples.

Outputs:
1) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_triangle.png (300 dpi)
2) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_triangle.svg
3) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_symmetric_scores.csv
4) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_directed_scores.csv
5) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_rank_scores.csv
6) bioinformatics/shap_analysis_scripts/results/interaction_features/approximate_interactions_top15_meta.json
"""

from __future__ import annotations

import json
import sys
import importlib.util
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config  # noqa: E402
from shap_analysis import compute_shap_values, get_gene_names, load_model_and_datasets  # noqa: E402


def load_plot_style() -> tuple[dict, dict, dict]:
    style_path = ROOT_DIR / "bioinformatics" / "plot_style_config.py"
    default_global = {"font_family": "Times New Roman", "base_font_size": 10, "axes_linewidth": 1.0}
    default_academic = {
        "axis_title_font_size": 12,
        "axis_title_font_weight": "bold",
        "tick_label_font_size": 10,
        "tick_label_font_weight": "bold",
        "axis_and_tick_linewidth": 1.0,
        "tick_length": 4,
        "grid_linewidth": 0.7,
        "figure_width": 5,
        "figure_height": 4,
    }
    default_export = {"dpi": 300, "facecolor": "white"}

    if not style_path.exists():
        return default_global, default_academic, default_export

    spec = importlib.util.spec_from_file_location("plot_style_config", style_path)
    if spec is None or spec.loader is None:
        return default_global, default_academic, default_export

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    global_style = getattr(mod, "GLOBAL_STYLE", default_global)
    academic_style = getattr(mod, "ACADEMIC_STYLE", default_academic)
    export_style = getattr(mod, "EXPORT_STYLE", default_export)
    return global_style, academic_style, export_style


def load_top15(results_dir: Path, class_name: str = "CC") -> List[str]:
    top_path = results_dir / "shap_top50_summary_detailed.json"
    if not top_path.exists():
        raise FileNotFoundError(f"Not found: {top_path}")
    obj = json.loads(top_path.read_text(encoding="utf-8"))
    if class_name not in obj or not isinstance(obj[class_name], list):
        raise ValueError(f"Class not found in JSON: {class_name}")
    top15 = [str(item["Gene"]).strip() for item in obj[class_name][:15] if "Gene" in item]
    if len(top15) < 15:
        raise ValueError(f"{class_name} Top15 insufficient count: {len(top15)}")
    return top15


def load_human_mask(results_dir: Path, gene_names: np.ndarray) -> np.ndarray:
    audit_path = results_dir / "human_filter_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"Not found: {audit_path}")
    audit = pd.read_csv(audit_path, encoding="utf-8-sig")
    required = {"Protein_ID", "Is_Human_9606"}
    if not required.issubset(set(audit.columns)):
        raise ValueError("human_filter_audit.csv is missing required columns")
    human_ids = set(
        audit.loc[audit["Is_Human_9606"] == 1, "Protein_ID"].astype(str).str.strip().tolist()
    )
    return np.array([str(g).strip() in human_ids for g in gene_names], dtype=bool)


def _corr_sum(shap_ref: np.ndarray, val_other: np.ndarray, inc: int) -> float:
    v = 0.0
    for j in range(0, len(shap_ref), inc):
        s_seg = shap_ref[j : j + inc]
        v_seg = val_other[j : j + inc]
        if np.std(v_seg) > 0 and np.std(s_seg) > 0:
            c = np.corrcoef(s_seg, v_seg)[0, 1]
            if np.isfinite(c):
                v += abs(float(c))
    return v


def approximate_interaction_score(index: int, other: int, shap_values: np.ndarray, x: np.ndarray) -> float:
    """
    Approximate interaction strength before SHAP approximate_interactions ranking.
    """
    x_ref = x[:, index]
    srt = np.argsort(x_ref)
    shap_ref = shap_values[:, index][srt]

    inc = max(min(int(len(x_ref) / 10.0), 50), 1)
    encoded_other = x[:, other][srt].astype(float, copy=False)
    if index == other or np.sum(np.abs(encoded_other)) < 1e-8:
        return 0.0

    val_v = _corr_sum(shap_ref, encoded_other, inc)
    nan_v = _corr_sum(shap_ref, np.isnan(encoded_other).astype(float), inc)
    return float(max(val_v, nan_v))


def safe_rank_score(order: np.ndarray, j_idx: int, n_features: int) -> float:
    """
    Convert approximate_interactions ranks to [0,1] scores; larger values rank higher.
    """
    pos = int(np.where(order == j_idx)[0][0])
    denom = max(n_features - 1, 1)
    return float(1.0 - pos / denom)


def plot_triangle_heatmap(
    matrix_df: pd.DataFrame,
    png_path: Path,
    svg_path: Path,
    global_style: dict,
    academic_style: dict,
    export_style: dict,
) -> None:
    plt.rcParams["font.family"] = global_style.get("font_family", "Times New Roman")
    plt.rcParams["font.size"] = global_style.get("base_font_size", 10)
    plt.rcParams["axes.linewidth"] = global_style.get("axes_linewidth", 1.0)

    data = matrix_df.values.astype(float)
    # note
    mask = np.triu(np.ones_like(data, dtype=bool), k=1)
    masked_data = np.ma.array(data, mask=mask)

    fig_w = max(float(academic_style.get("figure_width", 5)) * 1.8, 8.5)
    fig_h = max(float(academic_style.get("figure_height", 4)) * 1.8, 8.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = plt.cm.YlGnBu
    im = ax.imshow(masked_data, cmap=cmap, aspect="equal")

    # note
    n = data.shape[0]
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=float(academic_style.get("grid_linewidth", 0.7)),
    )
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(
        matrix_df.columns,
        rotation=45,
        ha="right",
        fontsize=int(academic_style.get("tick_label_font_size", 10)),
        fontweight=academic_style.get("tick_label_font_weight", "bold"),
    )
    ax.set_yticklabels(
        matrix_df.index,
        fontsize=int(academic_style.get("tick_label_font_size", 10)),
        fontweight=academic_style.get("tick_label_font_weight", "bold"),
    )
    # note
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(
        axis="both",
        which="major",
        length=float(academic_style.get("tick_length", 4)),
        width=float(academic_style.get("axis_and_tick_linewidth", 1.0)),
    )

    # note
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_frame_on(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Approximate Interaction Strength")
    cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(
        png_path,
        dpi=int(export_style.get("dpi", 300)),
        bbox_inches="tight",
        facecolor=export_style.get("facecolor", "white"),
        edgecolor="none",
    )
    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        facecolor=export_style.get("facecolor", "white"),
        edgecolor="none",
    )
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("Plot approximate_interactions Top15 triangular heatmap for all samples")
    print("=" * 72)

    config = Config()
    model_path = ROOT_DIR / "checkpoints" / "best_model.pth"
    results_dir = ROOT_DIR / "bioinformatics" / "shap_analysis_scripts" / "results"
    out_dir = results_dir / "interaction_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    global_style, academic_style, export_style = load_plot_style()

    top15 = load_top15(results_dir, class_name="CC")
    print(f"Top15(CC): {top15}")

    model, train_dataset, val_dataset, device = load_model_and_datasets(config, str(model_path))
    gene_names = np.array(get_gene_names(config.train_dir), dtype=object)
    shap_values, test_samples, _, _ = compute_shap_values(
        model=model,
        background_dataset=train_dataset,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=device,
        n_background=None,
    )

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    class_names = ckpt.get("class_names", ["CC", "NCC"])
    if "CC" not in class_names:
        raise ValueError(f"CC not found in model classes: {class_names}")
    cc_idx = class_names.index("CC")

    # note
    human_mask = load_human_mask(results_dir, gene_names)
    f_genes = gene_names[human_mask]
    f_samples = test_samples[:, human_mask]
    f_shap_cc = shap_values[cc_idx][:, human_mask]

    gene_to_idx: Dict[str, int] = {str(g): i for i, g in enumerate(f_genes.tolist())}
    missing = [g for g in top15 if g not in gene_to_idx]
    if missing:
        raise ValueError(f"The following Top15 proteins are missing from human-filtered features: {missing}")

    top_indices = [gene_to_idx[g] for g in top15]
    k = len(top15)
    n_features = f_samples.shape[1]

    directed = np.full((k, k), np.nan, dtype=float)
    rank_score = np.full((k, k), np.nan, dtype=float)

    for i, i_idx in enumerate(top_indices):
        order = shap.utils.approximate_interactions(i_idx, f_shap_cc, f_samples, feature_names=None)
        for j, j_idx in enumerate(top_indices):
            if i == j:
                directed[i, j] = 0.0
                rank_score[i, j] = 1.0
                continue
            directed[i, j] = approximate_interaction_score(i_idx, j_idx, f_shap_cc, f_samples)
            rank_score[i, j] = safe_rank_score(order, j_idx, n_features)

    symmetric = np.full((k, k), 0.0, dtype=float)
    for i in range(k):
        for j in range(k):
            if i == j:
                # note
                symmetric[i, j] = 0.0
            else:
                symmetric[i, j] = (directed[i, j] + directed[j, i]) / 2.0

    directed_df = pd.DataFrame(directed, index=top15, columns=top15)
    rank_df = pd.DataFrame(rank_score, index=top15, columns=top15)
    sym_df = pd.DataFrame(symmetric, index=top15, columns=top15)

    directed_csv = out_dir / "approximate_interactions_top15_directed_scores.csv"
    rank_csv = out_dir / "approximate_interactions_top15_rank_scores.csv"
    sym_csv = out_dir / "approximate_interactions_top15_symmetric_scores.csv"
    png_path = out_dir / "approximate_interactions_top15_triangle.png"
    svg_path = out_dir / "approximate_interactions_top15_triangle.svg"
    meta_path = out_dir / "approximate_interactions_top15_meta.json"

    directed_df.to_csv(directed_csv, encoding="utf-8-sig")
    rank_df.to_csv(rank_csv, encoding="utf-8-sig")
    sym_df.to_csv(sym_csv, encoding="utf-8-sig")
    plot_triangle_heatmap(sym_df, png_path, svg_path, global_style, academic_style, export_style)

    # note
    tri_pairs = []
    for i in range(k):
        for j in range(i):
            tri_pairs.append(
                {
                    "feature_a": top15[i],
                    "feature_b": top15[j],
                    "approx_interaction_strength": float(sym_df.iloc[i, j]),
                }
            )
    tri_pairs = sorted(tri_pairs, key=lambda x: x["approx_interaction_strength"], reverse=True)

    meta = {
        "class_used_for_shap": "CC",
        "samples_used": "ALL(train+val)",
        "top15_source": str(results_dir / "shap_top50_summary_detailed.json"),
        "human_filter_source": str(results_dir / "human_filter_audit.csv"),
        "top15_features": top15,
        "output_png": str(png_path),
        "output_svg": str(svg_path),
        "output_symmetric_csv": str(sym_csv),
        "output_directed_csv": str(directed_csv),
        "output_rank_csv": str(rank_csv),
        "top10_pairs_by_strength": tri_pairs[:10],
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nOutput complete:")
    print(f"- {png_path}")
    print(f"- {svg_path}")
    print(f"- {sym_csv}")
    print(f"- {meta_path}")
    print("\nTop 10 interactions:")
    for row in tri_pairs[:10]:
        print(f"  {row['feature_a']} x {row['feature_b']}: {row['approx_interaction_strength']:.4f}")


if __name__ == "__main__":
    main()
