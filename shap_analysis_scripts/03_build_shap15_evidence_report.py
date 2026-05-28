#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate an explanation report for SHAP top-15 discriminative ability (Markdown, summary plot, evidence table).

Input:
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap_top15_sig_rankings.csv
- bioinformatics/shap_analysis_scripts/results/interaction_features/low_shap_vs_sigtop30_interactions_all.csv

Outputs:
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap_top15_discriminative_evidence.md
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap15_evidence_summary.csv
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap15_evidence_summary.png
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap15_evidence_summary.svg
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]


def load_plot_style() -> tuple[dict, dict, dict]:
    style_path = ROOT_DIR / "bioinformatics" / "plot_style_config.py"
    default_global = {"font_family": "Times New Roman", "base_font_size": 12, "axes_linewidth": 1.5}
    default_academic = {
        "tick_label_font_size": 10,
        "tick_label_font_weight": "bold",
        "axis_and_tick_linewidth": 1.5,
        "tick_length": 5,
        "grid_linewidth": 1.0,
        "grid_alpha": 0.30,
        "grid_linestyle": "--",
        "figure_width": 5,
        "figure_height": 4,
        "title_font_size": 14,
        "title_font_weight": "bold",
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


def build_summary(rank_df: pd.DataFrame, pair_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rank_df = rank_df.copy()
    rank_df["sig_rank"] = pd.to_numeric(rank_df["sig_rank"], errors="coerce")

    pair_df = pair_df.copy()
    pair_df["interaction_strength"] = pd.to_numeric(pair_df["interaction_strength"], errors="coerce")
    pair_df["pct_all"] = pair_df["interaction_strength"].rank(pct=True)

    max_pair = (
        pair_df.sort_values(["protein", "interaction_strength"], ascending=[True, False])
        .groupby("protein", as_index=False)
        .first()
        .rename(
            columns={
                "protein": "Protein",
                "sig_partner": "Best_Sig_Partner",
                "sig_partner_rank": "Best_Sig_Partner_Rank",
                "interaction_strength": "Best_Interaction_Strength",
                "pct_all": "Best_Interaction_Percentile",
            }
        )
    )

    summary = rank_df.rename(
        columns={"shap_rank": "SHAP_Rank", "protein": "Protein", "sig_rank": "DE_Sig_Rank"}
    )
    summary = summary.merge(max_pair, on="Protein", how="left")

    def classify(row: pd.Series) -> str:
        if bool(row["in_sig_top30"]):
            return "Direct significant (Top30)"
        if pd.notna(row["DE_Sig_Rank"]):
            return "Significant but ranked after 30"
        return "Not significant"

    summary["Evidence_Type"] = summary.apply(classify, axis=1)

    low_or_nonsig = summary[summary["Evidence_Type"] != "Direct significant (Top30)"].copy()
    low_or_nonsig = low_or_nonsig.sort_values("Best_Interaction_Strength", ascending=False)
    return summary.sort_values("SHAP_Rank"), low_or_nonsig


def plot_evidence(
    summary: pd.DataFrame,
    low_or_nonsig: pd.DataFrame,
    pair_df: pd.DataFrame,
    png_path: Path,
    svg_path: Path,
    global_style: dict,
    academic_style: dict,
    export_style: dict,
) -> None:
    plt.rcParams["font.family"] = global_style.get("font_family", "Times New Roman")
    plt.rcParams["font.size"] = global_style.get("base_font_size", 12)
    plt.rcParams["axes.linewidth"] = global_style.get("axes_linewidth", 1.5)

    fig_w = float(academic_style.get("figure_width", 5)) * 2.6
    fig_h = float(academic_style.get("figure_height", 4)) * 1.35
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))

    # note
    label_map = {
        "Direct significant (Top30)": "Direct Sig (Top30)",
        "Significant but ranked after 30": "Sig but >30",
        "Not significant": "Non-significant",
    }
    order_cn = ["Direct significant (Top30)", "Significant but ranked after 30", "Not significant"]
    order_en = [label_map[x] for x in order_cn]
    color_map = {
        "Direct Sig (Top30)": "#1f77b4",
        "Sig but >30": "#ff7f0e",
        "Non-significant": "#d62728",
    }
    counts = (
        summary["Evidence_Type"]
        .map(label_map)
        .value_counts()
        .reindex(order_en)
        .fillna(0)
        .astype(int)
    )
    ax0 = axes[0]
    bars = ax0.bar(order_en, counts.values, color=[color_map[o] for o in order_en], alpha=0.90)
    for rect, c in zip(bars, counts.values):
        ax0.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.1, f"{c}", ha="center", va="bottom")
    ax0.set_ylabel("Protein Count")
    ax0.set_title("Evidence Composition in SHAP Top15", fontsize=int(academic_style.get("title_font_size", 14)))
    ax0.tick_params(
        axis="x",
        rotation=18,
        labelsize=int(academic_style.get("tick_label_font_size", 10)),
        width=float(academic_style.get("axis_and_tick_linewidth", 1.5)),
        length=float(academic_style.get("tick_length", 5)),
    )
    ax0.tick_params(
        axis="y",
        labelsize=int(academic_style.get("tick_label_font_size", 10)),
        width=float(academic_style.get("axis_and_tick_linewidth", 1.5)),
        length=float(academic_style.get("tick_length", 5)),
    )
    ax0.grid(axis="y", linestyle=academic_style.get("grid_linestyle", "--"),
             alpha=float(academic_style.get("grid_alpha", 0.30)),
             linewidth=float(academic_style.get("grid_linewidth", 1.0)))
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # note
    ax1 = axes[1]
    plot_df = low_or_nonsig.copy()
    y = np.arange(len(plot_df))
    vals = plot_df["Best_Interaction_Strength"].values
    labels = [
        f"{p} -> {q}(#{int(r)})"
        for p, q, r in zip(
            plot_df["Protein"], plot_df["Best_Sig_Partner"], plot_df["Best_Sig_Partner_Rank"]
        )
    ]
    bars2 = ax1.barh(y, vals, color="#2ca02c", alpha=0.88)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=int(academic_style.get("tick_label_font_size", 10)))
    ax1.invert_yaxis()
    ax1.set_xlabel("Best Approximate Interaction Strength")
    ax1.set_title("Best Interaction for Low-Rank/Non-Sig SHAP Proteins", fontsize=int(academic_style.get("title_font_size", 14)))

    median_v = float(pair_df["interaction_strength"].median())
    q75_v = float(pair_df["interaction_strength"].quantile(0.75))
    ax1.axvline(median_v, color="#666666", linestyle="--", linewidth=1.2, label=f"Median={median_v:.2f}")
    ax1.axvline(q75_v, color="#1f77b4", linestyle="--", linewidth=1.2, label=f"Q75={q75_v:.2f}")
    ax1.legend(loc="lower right", frameon=False)

    for b, v in zip(bars2, vals):
        ax1.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", ha="left", fontsize=9)

    ax1.grid(axis="x", linestyle=academic_style.get("grid_linestyle", "--"),
             alpha=float(academic_style.get("grid_alpha", 0.30)),
             linewidth=float(academic_style.get("grid_linewidth", 1.0)))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(
        axis="x",
        labelsize=int(academic_style.get("tick_label_font_size", 10)),
        width=float(academic_style.get("axis_and_tick_linewidth", 1.5)),
        length=float(academic_style.get("tick_length", 5)),
    )
    ax1.tick_params(
        axis="y",
        width=float(academic_style.get("axis_and_tick_linewidth", 1.5)),
        length=float(academic_style.get("tick_length", 5)),
    )

    fig.tight_layout()
    fig.savefig(png_path, dpi=int(export_style.get("dpi", 300)),
                facecolor=export_style.get("facecolor", "white"), bbox_inches="tight")
    fig.savefig(svg_path, format="svg",
                facecolor=export_style.get("facecolor", "white"), bbox_inches="tight")
    plt.close(fig)


def build_markdown(
    summary: pd.DataFrame,
    low_or_nonsig: pd.DataFrame,
    pair_df: pd.DataFrame,
    md_path: Path,
) -> None:
    n = len(summary)
    n_top30 = int((summary["Evidence_Type"] == "Direct significant (Top30)").sum())
    n_sig_low = int((summary["Evidence_Type"] == "Significant but ranked after 30").sum())
    n_nonsig = int((summary["Evidence_Type"] == "Not significant").sum())
    n_sig_total = n_top30 + n_sig_low

    median_v = float(pair_df["interaction_strength"].median())
    q75_v = float(pair_df["interaction_strength"].quantile(0.75))
    n_above_q75 = int((low_or_nonsig["Best_Interaction_Strength"] > q75_v).sum())

    top_pairs = low_or_nonsig.nlargest(5, "Best_Interaction_Strength")[
        ["Protein", "Best_Sig_Partner", "Best_Sig_Partner_Rank", "Best_Interaction_Strength"]
    ]

    lines = []
    lines.append("# SHAP top-15 protein discriminative evidence for manuscript results")
    lines.append("")
    lines.append("## 1. Summary")
    lines.append(
        f"- Among the top 15 SHAP proteins, **{n_top30}/{n}({n_top30/n:.1%})** are directly within the top 30 differential proteins, supporting consistency between statistical significance and model contribution."
    )
    lines.append(
        f"- When considering all significant proteins (FDR<0.05 and |log2FC|>=1), **{n_sig_total}/{n}({n_sig_total/n:.1%})** top 15 SHAP proteins are significant."
    )
    lines.append(
        f"- For the remaining proteins with lower-ranked or non-significant marginal effects(total {len(low_or_nonsig)} ), interactions with the top 30 significant proteins were observed; max interaction strength range **[{low_or_nonsig['Best_Interaction_Strength'].min():.2f}, {low_or_nonsig['Best_Interaction_Strength'].max():.2f}]**."
    )
    lines.append(
        f"- Among them, **{n_above_q75}/{len(low_or_nonsig)}** proteins had maximum interaction strengths above the upper quartile of all candidate interactions(Q75={q75_v:.2f}, median={median_v:.2f})."
    )
    lines.append(
        "- Therefore, the discriminative ability of the SHAP top-15 proteins can be explained by direct significant main effects and interaction effects mediated by significant proteins."
    )
    lines.append("")
    lines.append("## 2. Significance positions of SHAP top-15 proteins")
    lines.append("")
    lines.append("|SHAP rank|Protein|DE rank|Evidence type|Best significant partner|Partner rank|Max interaction strength|")
    lines.append("|---:|---|---:|---|---|---:|---:|")
    for _, r in summary.iterrows():
        sig_rank = "" if pd.isna(r["DE_Sig_Rank"]) else str(int(r["DE_Sig_Rank"]))
        partner = "" if pd.isna(r["Best_Sig_Partner"]) else str(r["Best_Sig_Partner"])
        partner_rank = "" if pd.isna(r["Best_Sig_Partner_Rank"]) else str(int(r["Best_Sig_Partner_Rank"]))
        best_s = "" if pd.isna(r["Best_Interaction_Strength"]) else f"{float(r['Best_Interaction_Strength']):.2f}"
        lines.append(
            f"|{int(r['SHAP_Rank'])}|{r['Protein']}|{sig_rank}|{r['Evidence_Type']}|{partner}|{partner_rank}|{best_s}|"
        )
    lines.append("")
    lines.append("## 3. Strongest interactions among lower-ranked or non-significant SHAP proteins (Top5)")
    lines.append("")
    lines.append("|Protein|Best significant partner|Partner DE rank|Interaction strength|")
    lines.append("|---|---|---:|---:|")
    for _, r in top_pairs.iterrows():
        lines.append(
            f"|{r['Protein']}|{r['Best_Sig_Partner']}|{int(r['Best_Sig_Partner_Rank'])}|{float(r['Best_Interaction_Strength']):.2f}|"
        )
    lines.append("")
    lines.append("## 4. Suggested manuscript wording")
    lines.append("")
    lines.append(
        "Some SHAP top-15 proteins directly overlap with differentially significant proteins, while others show weaker marginal significance but strong interactions with significant proteins, suggesting multivariate conditional contributions rather than univariate main effects."
    )
    lines.append("")
    lines.append("## 5. Related figure and table files")
    lines.append("")
    lines.append("- Summary plot:`shap15_evidence_summary.png` / `shap15_evidence_summary.svg`")
    lines.append("- Summary table:`shap15_evidence_summary.csv`")
    lines.append("- Raw interaction details:`low_shap_vs_sigtop30_interactions_all.csv`")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_dir = ROOT_DIR / "bioinformatics" / "shap_analysis_scripts" / "results" / "interaction_features"
    rank_path = out_dir / "shap_top15_sig_rankings.csv"
    pair_path = out_dir / "low_shap_vs_sigtop30_interactions_all.csv"

    if not rank_path.exists():
        raise FileNotFoundError(f"Missing file: {rank_path}")
    if not pair_path.exists():
        raise FileNotFoundError(f"Missing file: {pair_path}")

    rank_df = pd.read_csv(rank_path)
    pair_df = pd.read_csv(pair_path)
    summary, low_or_nonsig = build_summary(rank_df, pair_df)

    summary_csv = out_dir / "shap15_evidence_summary.csv"
    fig_png = out_dir / "shap15_evidence_summary.png"
    fig_svg = out_dir / "shap15_evidence_summary.svg"
    md_path = out_dir / "shap_top15_discriminative_evidence.md"

    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    global_style, academic_style, export_style = load_plot_style()
    plot_evidence(summary, low_or_nonsig, pair_df, fig_png, fig_svg, global_style, academic_style, export_style)
    build_markdown(summary, low_or_nonsig, pair_df, md_path)

    print("Output complete:")
    print(f"- {summary_csv}")
    print(f"- {fig_png}")
    print(f"- {fig_svg}")
    print(f"- {md_path}")


if __name__ == "__main__":
    main()
