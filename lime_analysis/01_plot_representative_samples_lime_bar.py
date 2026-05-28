#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _lime_common import (
    build_lime_explainer,
    build_model_bundle,
    lime_top_features_for_label,
    load_plot_style,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "bioinformatics" / "lime_analysis" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _pick_ncc_true_negative(bundle: dict) -> int:
    class_names = bundle["class_names"]
    y_all = bundle["y_all"]
    pred_all = bundle["pred_all"]
    probs_all = bundle["probs_all"]

    ncc_idx = class_names.index("NCC")
    mask = (y_all == ncc_idx) & (pred_all == ncc_idx)
    candidates = np.where(mask)[0]
    if len(candidates) == 0:
        raise ValueError("No NCC true-negative sample found.")
    return int(candidates[np.argmax(probs_all[candidates, ncc_idx])])


def _pick_cc_true_positive(bundle: dict) -> int:
    class_names = bundle["class_names"]
    y_all = bundle["y_all"]
    pred_all = bundle["pred_all"]
    probs_all = bundle["probs_all"]

    cc_idx = class_names.index("CC")
    mask = (y_all == cc_idx) & (pred_all == cc_idx)
    candidates = np.where(mask)[0]
    if len(candidates) == 0:
        raise ValueError("No CC true-positive sample found.")
    return int(candidates[np.argmax(probs_all[candidates, cc_idx])])


def _plot_single_lime_bar(
    df: pd.DataFrame,
    sample_name: str,
    true_label: str,
    pred_label: str,
    pred_prob: float,
    out_prefix: Path,
    global_style: dict,
    academic_style: dict,
    export_style: dict,
) -> None:
    plt.rcParams["font.family"] = global_style.get("font_family", "Times New Roman")
    plt.rcParams["font.size"] = global_style.get("base_font_size", 12)
    plt.rcParams["axes.linewidth"] = global_style.get("axes_linewidth", 1.5)

    # note
    pos_face = "#CDECCF"  # pastel green
    neg_face = "#F6D1E6"  # pastel pink
    pos_edge = "#1B7F3A"  # dark green
    neg_edge = "#7A1D63"  # dark magenta

    plot_df = df.copy()
    plot_df["direction"] = np.where(plot_df["weight"] >= 0, "support", "against")
    plot_df = plot_df.sort_values("weight", ascending=True).reset_index(drop=True)

    fig_w = float(academic_style.get("figure_width", 5)) * 1.6
    fig_h = float(academic_style.get("figure_height", 4)) * 1.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    y = np.arange(len(plot_df))
    colors = [pos_face if w >= 0 else neg_face for w in plot_df["weight"].values]
    edge_colors = [pos_edge if w >= 0 else neg_edge for w in plot_df["weight"].values]
    bars = ax.barh(
        y,
        plot_df["weight"].values,
        color=colors,
        edgecolor=edge_colors,
        linewidth=1.6,
        alpha=0.95,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        plot_df["feature"].tolist(),
        fontsize=int(academic_style.get("tick_label_font_size", 10)),
        fontweight=academic_style.get("tick_label_font_weight", "bold"),
    )
    ax.set_xlabel(
        "LIME Weight",
        fontsize=int(academic_style.get("axis_title_font_size", 12)),
        fontweight=academic_style.get("axis_title_font_weight", "bold"),
    )
    ax.set_title(
        f"{sample_name} ({true_label} -> {pred_label})",
        fontsize=int(academic_style.get("title_font_size", 14)),
        fontweight=academic_style.get("title_font_weight", "bold"),
    )
    ax.axvline(0, color="black", linewidth=1.2)
    ax.grid(
        axis="x",
        linestyle=academic_style.get("grid_linestyle", "--"),
        linewidth=float(academic_style.get("grid_linewidth", 1.0)),
        alpha=float(academic_style.get("grid_alpha", 0.30)),
    )

    for spine in ax.spines.values():
        spine.set_linewidth(float(academic_style.get("axis_and_tick_linewidth", 1.5)))
    ax.tick_params(
        axis="both",
        width=float(academic_style.get("axis_and_tick_linewidth", 1.5)),
        length=float(academic_style.get("tick_length", 6)),
    )

    for b, w in zip(bars, plot_df["weight"].values):
        x = b.get_width()
        xlim = ax.get_xlim()
        xspan = xlim[1] - xlim[0]
        inside_thresh = 0.10 * xspan
        place_inside = abs(x) >= inside_thresh

        if place_inside:
            tx = x - 0.01 * xspan if x >= 0 else x + 0.01 * xspan
            ha = "right" if x >= 0 else "left"
        else:
            tx = x + 0.01 * xspan if x >= 0 else x - 0.01 * xspan
            ha = "left" if x >= 0 else "right"

        ax.text(
            tx,
            b.get_y() + b.get_height() / 2,
            f"{w:.3f}",
            va="center",
            ha=ha,
            fontsize=9,
            color="black",
            fontweight="bold",
        )

    note = f"Pred prob ({pred_label}): {pred_prob:.3f}"
    ax.text(0.98, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(
        f"{out_prefix}.png",
        dpi=int(export_style.get("dpi", 300)),
        bbox_inches="tight",
        facecolor=export_style.get("facecolor", "white"),
    )
    fig.savefig(
        f"{out_prefix}.svg",
        format="svg",
        bbox_inches="tight",
        facecolor=export_style.get("facecolor", "white"),
    )
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("LIME representative sample bar plots: CC true-positive and NCC true-negative with highest confidence")
    print("=" * 72)

    global_style, academic_style, export_style = load_plot_style()
    bundle = build_model_bundle()

    class_names = bundle["class_names"]
    sample_names = bundle["sample_names"]
    x_all = bundle["x_all"]
    y_all = bundle["y_all"]
    pred_all = bundle["pred_all"]
    probs_all = bundle["probs_all"]
    feature_names = bundle["feature_names"]
    predict_proba_fn = bundle["predict_proba_fn"]

    cc47_idx = _pick_cc_true_positive(bundle)
    ncc_tn_idx = _pick_ncc_true_negative(bundle)

    explainer = build_lime_explainer(
        x_train=bundle["x_train"],
        feature_names=feature_names,
        class_names=class_names,
        random_state=42,
    )

    rows = []
    for tag, idx in [("CC_true_positive_auto_best", cc47_idx), ("NCC_true_negative", ncc_tn_idx)]:
        x = x_all[idx]
        true_idx = int(y_all[idx])
        pred_idx = int(pred_all[idx])
        pred_prob = float(probs_all[idx, pred_idx])

        exp = explainer.explain_instance(
            data_row=x,
            predict_fn=predict_proba_fn,
            labels=[pred_idx],
            num_features=15,
            num_samples=2000,
        )
        top_df = lime_top_features_for_label(exp, pred_idx, feature_names).head(15).copy()
        top_df["sample_name"] = sample_names[idx]
        top_df["tag"] = tag
        top_df["true_label"] = class_names[true_idx]
        top_df["pred_label"] = class_names[pred_idx]
        top_df["pred_prob"] = pred_prob
        top_df["rank"] = np.arange(1, len(top_df) + 1)
        rows.append(top_df)

        out_prefix = OUT_DIR / f"lime_bar_{tag}"
        _plot_single_lime_bar(
            df=top_df,
            sample_name=sample_names[idx],
            true_label=class_names[true_idx],
            pred_label=class_names[pred_idx],
            pred_prob=pred_prob,
            out_prefix=out_prefix,
            global_style=global_style,
            academic_style=academic_style,
            export_style=export_style,
        )
        print(f"[ok] {out_prefix}.png/.svg")

    out_csv = OUT_DIR / "lime_representative_samples_top15.csv"
    pd.concat(rows, ignore_index=True).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[ok] {out_csv}")


if __name__ == "__main__":
    main()
