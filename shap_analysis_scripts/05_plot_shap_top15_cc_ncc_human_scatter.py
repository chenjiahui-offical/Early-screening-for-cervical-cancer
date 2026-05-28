#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Based on the top 15 features from shap_combined_CC / shap_importance_CC_detailed.csv. 
Make CC vs NCC comparison scatter plots in the human-intersection data.

Outputs:
1) bioinformatics/shap_analysis_scripts/results/top15_feature_cc_ncc_comparison/top15_cc_ncc_stats.csv
2) bioinformatics/shap_analysis_scripts/results/top15_feature_cc_ncc_comparison/top15_cc_ncc_panel.png
3) bioinformatics/shap_analysis_scripts/results/top15_feature_cc_ncc_comparison/top15_cc_ncc_panel.svg
4) bioinformatics/shap_analysis_scripts/results/top15_feature_cc_ncc_comparison/single/*.png/*.svg
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


ROOT_DIR = Path(__file__).resolve().parents[2]
SHAP_DIR = ROOT_DIR / "bioinformatics" / "shap_analysis_scripts"
SHAP_RESULTS_DIR = SHAP_DIR / "results"
HUMAN_DATA_DIR = ROOT_DIR / "bioinformatics" / "raw_data"
OUT_DIR = SHAP_RESULTS_DIR / "top15_feature_cc_ncc_comparison"
SINGLE_DIR = OUT_DIR / "single"


def load_top15_from_cc_shap(shap_cc_csv: Path) -> List[str]:
    if not shap_cc_csv.exists():
        raise FileNotFoundError(f"File not found: {shap_cc_csv}")
    df = pd.read_csv(shap_cc_csv)
    if "Gene" not in df.columns:
        raise ValueError(f"{shap_cc_csv} missing Gene column")
    top15 = df["Gene"].astype(str).str.strip().head(15).tolist()
    if len(top15) < 15:
        raise ValueError(f"Top 15 features are insufficient; current count {len(top15)} ")
    return top15


def load_group_table(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "Protein IDs" not in df.columns:
        raise ValueError(f"{csv_path} missing columns: Protein IDs")

    drop_cols = [c for c in ["Protein IDs", "Gene names", "Gene Names"] if c in df.columns]
    value_cols = [c for c in df.columns if c not in drop_cols]
    if len(value_cols) == 0:
        raise ValueError(f"{csv_path} No sample intensity columns detected")

    out = df[["Protein IDs"] + value_cols].copy()
    out["Protein IDs"] = out["Protein IDs"].astype(str).str.strip()
    out = out[out["Protein IDs"] != ""]
    out = out.drop_duplicates(subset=["Protein IDs"], keep="first").set_index("Protein IDs")

    for c in value_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def format_p_value(p: float) -> str:
    if not np.isfinite(p):
        return "nan"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.3f}"


def draw_one_axis(
    ax: plt.Axes,
    ncc_log2: np.ndarray,
    cc_log2: np.ndarray,
    protein_id: str,
    p_value: float,
    log2fc_cc_vs_ncc: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)

    x_ncc = rng.normal(loc=0.0, scale=0.10, size=len(ncc_log2))
    x_cc = rng.normal(loc=1.0, scale=0.10, size=len(cc_log2))

    ax.scatter(x_ncc, ncc_log2, s=16, c="#2ca25f", alpha=0.45, edgecolors="white", linewidths=0.2)
    ax.scatter(x_cc, cc_log2, s=16, c="#984ea3", alpha=0.45, edgecolors="white", linewidths=0.2)

    ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["NCC", "CC"], fontweight="bold")
    ax.set_title(protein_id, fontsize=11, fontweight="bold")

    text = f"P-value: {format_p_value(p_value)}\nLog2FC: {log2fc_cc_vs_ncc:.2f}"
    ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=16)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    ax.tick_params(axis="both", width=1.0, labelsize=9)


def main() -> None:
    print("=" * 72)
    print("CC vs NCC comparison of SHAP top-15 features in the human-intersection data")
    print("=" * 72)

    shap_cc_csv = SHAP_RESULTS_DIR / "shap_importance_CC_detailed.csv"
    cc_csv = HUMAN_DATA_DIR / "CC.csv"
    ncc_csv = HUMAN_DATA_DIR / "NCC.csv"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SINGLE_DIR.mkdir(parents=True, exist_ok=True)

    top15 = load_top15_from_cc_shap(shap_cc_csv)
    cc_df = load_group_table(cc_csv)
    ncc_df = load_group_table(ncc_csv)

    stats_rows = []
    valid_items = []

    for rank, pid in enumerate(top15, start=1):
        if pid not in cc_df.index or pid not in ncc_df.index:
            print(f"[warn] {pid} is not in the CC/NCC human intersection; skipped")
            continue

        cc_raw = cc_df.loc[pid].to_numpy(dtype=float)
        ncc_raw = ncc_df.loc[pid].to_numpy(dtype=float)

        cc_log2 = np.log2(cc_raw + 1.0)
        ncc_log2 = np.log2(ncc_raw + 1.0)

        try:
            _, p_value = mannwhitneyu(cc_log2, ncc_log2, alternative="two-sided")
        except Exception:
            p_value = math.nan

        log2fc = float(np.mean(cc_log2) - np.mean(ncc_log2))

        stats_rows.append(
            {
                "Rank": rank,
                "Protein_ID": pid,
                "n_CC": int(len(cc_log2)),
                "n_NCC": int(len(ncc_log2)),
                "mean_CC_log2": float(np.mean(cc_log2)),
                "mean_NCC_log2": float(np.mean(ncc_log2)),
                "log2FC_CC_vs_NCC": log2fc,
                "p_value": float(p_value) if np.isfinite(p_value) else math.nan,
            }
        )
        valid_items.append((rank, pid, ncc_log2, cc_log2, p_value, log2fc))

    if len(valid_items) == 0:
        raise ValueError("No top-15 features are available for plotting; check input files.")

    stats_df = pd.DataFrame(stats_rows).sort_values("Rank")
    stats_csv = OUT_DIR / "top15_cc_ncc_stats.csv"
    stats_df.to_csv(stats_csv, index=False, encoding="utf-8-sig")

    # note
    for rank, pid, ncc_log2, cc_log2, p_value, log2fc in valid_items:
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        draw_one_axis(ax, ncc_log2, cc_log2, pid, p_value, log2fc, seed=2026 + rank)
        ax.set_ylabel("log2(Intensity+1)", fontsize=10, fontweight="bold")
        fig.tight_layout()

        prefix = SINGLE_DIR / f"{rank:02d}_{pid}_cc_vs_ncc"
        fig.savefig(f"{prefix}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(f"{prefix}.svg", format="svg", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # note
    ncols = 5
    nrows = math.ceil(len(valid_items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.0))
    axes = np.array(axes).reshape(-1)

    for i, (rank, pid, ncc_log2, cc_log2, p_value, log2fc) in enumerate(valid_items):
        draw_one_axis(axes[i], ncc_log2, cc_log2, pid, p_value, log2fc, seed=3026 + rank)
        if i % ncols == 0:
            axes[i].set_ylabel("log2(Intensity+1)", fontsize=10, fontweight="bold")

    for j in range(len(valid_items), len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    panel_png = OUT_DIR / "top15_cc_ncc_panel.png"
    panel_svg = OUT_DIR / "top15_cc_ncc_panel.svg"
    fig.savefig(panel_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(panel_svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("\nOutput complete:")
    print(f"- {stats_csv}")
    print(f"- {panel_png}")
    print(f"- {panel_svg}")
    print(f"- {SINGLE_DIR}")


if __name__ == "__main__":
    main()

