#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.transforms import Bbox

from _lime_common import (
    build_lime_explainer,
    build_model_bundle,
    lime_top_features_for_label,
    load_plot_style,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "bioinformatics" / "lime_analysis" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_group_summary(all_df: pd.DataFrame, group_name: str) -> pd.DataFrame:
    sub = all_df[all_df["pred_label"] == group_name].copy()
    if sub.empty:
        raise ValueError(f"Group {group_name} has no samples.")
    summary = (
        sub.groupby("feature", as_index=False)
        .agg(
            frequency=("feature", "count"),
            mean_abs_weight=("abs_weight", "mean"),
        )
        .sort_values(["frequency", "mean_abs_weight"], ascending=[False, False])
        .head(15)
        .reset_index(drop=True)
    )
    summary["group"] = group_name
    summary["rank"] = np.arange(1, len(summary) + 1)
    return summary


def _plot_polar_frequency(
    df: pd.DataFrame,
    group_name: str,
    out_png: Path,
    out_svg: Path,
    global_style: dict,
    academic_style: dict,
    export_style: dict,
) -> None:
    plt.rcParams["font.family"] = global_style.get("font_family", "Times New Roman")
    plt.rcParams["font.size"] = global_style.get("base_font_size", 12)
    plt.rcParams["axes.linewidth"] = global_style.get("axes_linewidth", 1.2)

    # note
    cmap = LinearSegmentedColormap.from_list(
        "pastel_polar",
        ["#8D7EA8", "#D79AB2", "#F08A9B", "#F3B89B"],
    )
    # note
    norm = Normalize(vmin=float(df["mean_abs_weight"].min()), vmax=float(df["mean_abs_weight"].max()))
    colors = [cmap(norm(v)) for v in df["mean_abs_weight"].values]

    n = len(df)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    bar_width = (2.0 * np.pi / n) * 0.90

    max_freq = float(df["frequency"].max())
    inner_radius = max(3.0, max_freq * 0.45)
    heights = df["frequency"].values.astype(float)

    fig_w = float(academic_style.get("figure_width", 5)) * 2.4
    fig_h = float(academic_style.get("figure_height", 4)) * 2.4
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_subplot(111, projection="polar", facecolor="white")
    ax.set_theta_direction(-1)
    ax.set_theta_offset(np.pi / 2.0)

    bars = ax.bar(
        angles,
        heights,
        width=bar_width,
        bottom=inner_radius,
        color=colors,
        edgecolor="#3A2E47",
        linewidth=1.6,
        alpha=0.95,
        align="center",
        zorder=3,
    )

    # note
    center = plt.Circle((0, 0), inner_radius * 0.98, transform=ax.transData._b, color="white", zorder=4)
    ax.add_artist(center)

    # note
    r_top = inner_radius + max_freq * 1.12
    line_end_r = []
    for ang, h in zip(angles, heights):
        r_end = inner_radius + h + max_freq * 0.10
        line_end_r.append(r_end)
        ax.plot([ang, ang], [inner_radius, r_end], linestyle=(0, (4, 4)), color="#222222", linewidth=1.2, zorder=5)
        ax.scatter([ang], [r_end], s=55, color="#1E1E1E", zorder=5)

    # note
    label_r = inner_radius + max_freq * 1.32
    for ang, feat in zip(angles, df["feature"].values):
        ax.text(
            ang,
            label_r,
            str(feat),
            ha="center",
            va="center",
            fontsize=int(academic_style.get("tick_label_font_size", 10)),
            fontweight=academic_style.get("tick_label_font_weight", "bold"),
            clip_on=False,
        )

    # note
    num_texts = []
    for bar, h, r_end in zip(bars, heights, line_end_r):
        ang = bar.get_x() + bar.get_width() / 2.0
        rr = r_end + max_freq * 0.03
        t = ax.text(ang, rr, f"{int(h)}", ha="center", va="center", fontsize=9, fontweight="bold", color="#222222")
        num_texts.append(t)

    # note
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    point_boxes = []
    point_radius_px = 7.0
    for ang, r_end in zip(angles, line_end_r):
        px, py = ax.transData.transform((ang, r_end))
        point_boxes.append(Bbox.from_bounds(px - point_radius_px, py - point_radius_px, 2 * point_radius_px, 2 * point_radius_px))

    placed_boxes = []
    r_step = max_freq * 0.02
    max_iter = 20
    for t, r_end, pbox in zip(num_texts, line_end_r, point_boxes):
        theta = t.get_position()[0]
        r0 = t.get_position()[1]
        tries = 0
        while tries < max_iter:
            fig.canvas.draw()
            bbox = t.get_window_extent(renderer=renderer)
            overlap_point = bbox.overlaps(pbox)
            overlap_text = any(bbox.overlaps(pb) for pb in placed_boxes)
            if not overlap_point and not overlap_text:
                placed_boxes.append(bbox)
                break
            tries += 1
            t.set_position((theta, r0 + tries * r_step))
        if tries >= max_iter:
            fig.canvas.draw()
            placed_boxes.append(t.get_window_extent(renderer=renderer))

    # note
    ax.set_yticks(inner_radius + np.array([max_freq * (1.0 / 3.0), max_freq * (2.0 / 3.0), max_freq * 1.00]))
    # note
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.grid(color="#BDBDBD", linewidth=1.1, alpha=0.9)
    ax.spines["polar"].set_visible(False)
    ax.set_ylim(0, inner_radius + max_freq * 1.35)

    title = f"LIME Top15 Frequency (Pred={group_name})"
    ax.set_title(
        title,
        pad=24,
        fontsize=int(academic_style.get("title_font_size", 14)),
        fontweight=academic_style.get("title_font_weight", "bold"),
    )

    # note
    cax = fig.add_axes([0.33, 0.05, 0.34, 0.018])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, width=1.0, length=3)
    cb.set_label("Mean |LIME Weight|", fontsize=10, fontweight="bold")

    fig.savefig(out_png, dpi=int(export_style.get("dpi", 300)), bbox_inches="tight", facecolor="white")
    fig.savefig(out_svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("LIME top-15 frequency polar plot grouped by prediction (CC/NCC)")
    print("=" * 72)

    global_style, academic_style, export_style = load_plot_style()
    bundle = build_model_bundle()

    sample_names = bundle["sample_names"]
    x_all = bundle["x_all"]
    pred_all = bundle["pred_all"]
    class_names = bundle["class_names"]
    feature_names = bundle["feature_names"]
    predict_proba_fn = bundle["predict_proba_fn"]

    explainer = build_lime_explainer(
        x_train=bundle["x_train"],
        feature_names=feature_names,
        class_names=class_names,
        random_state=42,
    )

    all_rows = []
    for i in range(len(x_all)):
        pred_idx = int(pred_all[i])
        exp = explainer.explain_instance(
            data_row=x_all[i],
            predict_fn=predict_proba_fn,
            labels=[pred_idx],
            num_features=15,
            num_samples=1200,
        )
        top_df = lime_top_features_for_label(exp, pred_idx, feature_names).head(15).copy()
        top_df["sample_name"] = sample_names[i]
        top_df["pred_label"] = class_names[pred_idx]
        top_df["rank"] = np.arange(1, len(top_df) + 1)
        all_rows.append(top_df[["sample_name", "pred_label", "rank", "feature", "weight", "abs_weight"]])

        if (i + 1) % 50 == 0 or (i + 1) == len(x_all):
            print(f"progress: {i+1}/{len(x_all)}")

    all_df = pd.concat(all_rows, ignore_index=True)
    detail_csv = OUT_DIR / "lime_cohort_all_samples_top15_details.csv"
    all_df.to_csv(detail_csv, index=False, encoding="utf-8-sig")

    cc_summary = _build_group_summary(all_df, "CC")
    ncc_summary = _build_group_summary(all_df, "NCC")
    summary_csv = OUT_DIR / "lime_grouped_top15_frequency.csv"
    pd.concat([cc_summary, ncc_summary], ignore_index=True).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    cc_png = OUT_DIR / "lime_top15_frequency_polar_pred_CC.png"
    cc_svg = OUT_DIR / "lime_top15_frequency_polar_pred_CC.svg"
    ncc_png = OUT_DIR / "lime_top15_frequency_polar_pred_NCC.png"
    ncc_svg = OUT_DIR / "lime_top15_frequency_polar_pred_NCC.svg"

    _plot_polar_frequency(cc_summary, "CC", cc_png, cc_svg, global_style, academic_style, export_style)
    _plot_polar_frequency(ncc_summary, "NCC", ncc_png, ncc_svg, global_style, academic_style, export_style)

    print(f"[ok] {detail_csv}")
    print(f"[ok] {summary_csv}")
    print(f"[ok] {cc_png}")
    print(f"[ok] {cc_svg}")
    print(f"[ok] {ncc_png}")
    print(f"[ok] {ncc_svg}")


if __name__ == "__main__":
    main()
