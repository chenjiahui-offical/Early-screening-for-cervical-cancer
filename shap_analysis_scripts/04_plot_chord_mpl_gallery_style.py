#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate static PNG and SVG chord plots close to the python-graph-gallery style.

Library:
- mpl_chord_diagram

Input:
- bioinformatics/shap_analysis_scripts/results/interaction_features/shap15_vs_sigtop30_interactions_all.csv

Rules:
- Keep only interaction_strength > 6
- Split into two groups:
  1) shap_in_sig_top30 = True
  2) shap_in_sig_top30 = False
"""

from __future__ import annotations

import colorsys
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_chord_diagram import chord_diagram


ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "bioinformatics" / "shap_analysis_scripts" / "results" / "interaction_features"
INPUT_CSV = OUT_DIR / "shap15_vs_sigtop30_interactions_all.csv"
THRESHOLD = 6.0


def build_matrix(df: pd.DataFrame, in_group: bool):
    sub = df[(df["shap_in_sig_top30"] == in_group) & (df["interaction_strength"] > THRESHOLD)].copy()
    if sub.empty:
        return None, None, None

    # note
    sig_all = (
        sub[["sig_protein", "sig_rank"]]
        .drop_duplicates()
        .sort_values("sig_rank", ascending=True)["sig_protein"]
        .tolist()
    )
    shap_group = (
        sub[["shap_protein", "shap_rank"]]
        .drop_duplicates()
        .sort_values("shap_rank", ascending=True)["shap_protein"]
        .tolist()
    )

    # note
    left_ids = [f"L::{x}" for x in sig_all]
    right_ids = [f"R::{x}" for x in shap_group]
    all_ids = left_ids + right_ids
    node_index = {nid: i for i, nid in enumerate(all_ids)}
    names = [nid.split("::", 1)[1] for nid in all_ids]

    n = len(all_ids)
    mat = np.zeros((n, n), dtype=float)

    for _, r in sub.iterrows():
        l = f"L::{str(r['sig_protein'])}"
        s = f"R::{str(r['shap_protein'])}"
        v = float(r["interaction_strength"])
        i, j = node_index[l], node_index[s]
        mat[i, j] += v
        mat[j, i] += v

    return mat, names, {
        "sig_nodes": len(sig_all),
        "shap_nodes": len(shap_group),
        "edges": len(sub),
        "shap_names": shap_group,
    }


def build_global_shap_color_map(df: pd.DataFrame) -> Dict[str, str]:
    # note
    shap_all = (
        df[df["interaction_strength"] > THRESHOLD][["shap_protein", "shap_rank"]]
        .drop_duplicates()
        .sort_values(["shap_rank", "shap_protein"], ascending=[True, True])["shap_protein"]
        .tolist()
    )

    vivid_palette = [
        "#E53935", "#FB8C00", "#D81B60", "#8E24AA", "#F4511E",
        "#C2185B", "#FF7043", "#EF5350", "#AB47BC", "#FF9800",
        "#EC407A", "#7B1FA2", "#FF5722", "#AD1457", "#F06292",
        "#FDD835", "#7CB342", "#00ACC1", "#3949AB", "#43A047",
    ]

    color_map: Dict[str, str] = {}
    for i, p in enumerate(shap_all):
        if i < len(vivid_palette):
            color_map[p] = vivid_palette[i]
        else:
            # note
            h = (i * 0.618033988749895) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
            color_map[p] = "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))
    return color_map


def build_left_colors(n_left: int) -> List[str]:
    # note
    left_palette = [
        "#1E88E5", "#1565C0", "#00ACC1", "#3949AB", "#00897B",
        "#039BE5", "#5E35B1", "#1976D2", "#0097A7", "#3F51B5",
    ]
    colors = [left_palette[i % len(left_palette)] for i in range(n_left)]
    return colors


def plot_one(mat, names, meta, shap_color_map: Dict[str, str], out_png: Path, out_svg: Path) -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.weight"] = "normal"

    fig = plt.figure(figsize=(8.6, 8.6), facecolor="white")
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")

    n_left = int(meta["sig_nodes"])
    shap_names = list(meta.get("shap_names", []))
    left_colors = build_left_colors(n_left)
    # note
    right_colors = [shap_color_map.get(p, "#9E9E9E") for p in shap_names]
    colors = left_colors + right_colors

    # note
    n_left = int(meta["sig_nodes"])
    names_for_chord = list(names)
    for i in range(n_left, len(names_for_chord)):
        names_for_chord[i] = ""

    node_pos = chord_diagram(
        mat,
        names=names_for_chord,
        ax=ax,
        colors=colors,            # note
        chord_colors=colors,      # note
        alpha=0.78,
        use_gradient=True,
        width=0.115,
        pad=2.2,
        gap=0.04,
        chordwidth=0.72,
        fontsize=10,
        fontcolor="black",
        sort="size",
    )

    # note
    for idx in range(n_left, len(names)):
        x, y, rot = node_pos[idx]
        ax.text(
            x, y, names[idx],
            rotation=rot,
            rotation_mode="anchor",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="black",
        )

    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(out_svg, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("Plot gallery-style chord diagram (mpl_chord_diagram, threshold > 6)")
    print("=" * 72)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    if df["shap_in_sig_top30"].dtype != bool:
        df["shap_in_sig_top30"] = df["shap_in_sig_top30"].astype(str).str.lower().isin(
            ["true", "1", "t", "yes"]
        )

    in_mat, in_names, in_meta = build_matrix(df, True)
    out_mat, out_names, out_meta = build_matrix(df, False)
    shap_color_map = build_global_shap_color_map(df)

    in_png = OUT_DIR / "chord_gallery_shapTop15_inSigTop30_vs_sigTop30_gt6.png"
    in_svg = OUT_DIR / "chord_gallery_shapTop15_inSigTop30_vs_sigTop30_gt6.svg"
    out_png = OUT_DIR / "chord_gallery_shapTop15_notInSigTop30_vs_sigTop30_gt6.png"
    out_svg = OUT_DIR / "chord_gallery_shapTop15_notInSigTop30_vs_sigTop30_gt6.svg"

    if in_mat is not None:
        plot_one(in_mat, in_names, in_meta, shap_color_map, in_png, in_svg)
        print(f"[ok] {in_png}")
        print(f"[ok] {in_svg}")
    else:
        print("[warn] No data after in-group filtering")

    if out_mat is not None:
        plot_one(out_mat, out_names, out_meta, shap_color_map, out_png, out_svg)
        print(f"[ok] {out_png}")
        print(f"[ok] {out_svg}")
    else:
        print("[warn] No data after out-group filtering")

    meta = {
        "threshold": THRESHOLD,
        "input_csv": str(INPUT_CSV),
        "outputs": {
            "in_group": {
                "png": str(in_png),
                "svg": str(in_svg),
                **({} if in_meta is None else in_meta),
            },
            "out_group": {
                "png": str(out_png),
                "svg": str(out_svg),
                **({} if out_meta is None else out_meta),
            },
        },
        "global_shap_color_map": shap_color_map,
    }
    meta_path = OUT_DIR / "chord_gallery_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {meta_path}")


if __name__ == "__main__":
    main()
