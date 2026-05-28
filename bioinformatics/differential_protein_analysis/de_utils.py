"""
Common utilities for differential protein analysis
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def _find_category_file(category_dir: Path, category_name: str) -> Path:
    csv_file = category_dir / f"{category_name}.csv"
    xlsx_file = category_dir / f"{category_name}.xlsx"
    if csv_file.exists():
        return csv_file
    if xlsx_file.exists():
        return xlsx_file
    raise FileNotFoundError(
        f"Class file not found: {csv_file} or {xlsx_file}"
    )


def _rename_sample_column(category: str, col) -> str:
    """
    Column-name normalization:
    1) Intensity_x / intensity_x -> class_x
    2) prefix_Intensity_x -> class_prefix_x
    """
    col_str = str(col).strip()
    low = col_str.lower()

    m1 = re.match(r"^intensity[_\s]+(.+)$", col_str, flags=re.IGNORECASE)
    if m1:
        sample_id = m1.group(1).strip().replace(" ", "_")
        return f"{category}_{sample_id}"

    m2 = re.match(r"^(.*)_intensity_(.+)$", col_str, flags=re.IGNORECASE)
    if m2:
        prefix = m2.group(1).strip().replace(" ", "_")
        sample_id = m2.group(2).strip().replace(" ", "_")
        if prefix == "":
            return f"{category}_{sample_id}"
        return f"{category}_{prefix}_{sample_id}"

    return f"{category}_{col_str.replace(' ', '_')}"


def load_clean_merged_data(clean_path: Path):
    """
    Read and merge from dataset/clean:
    - merged_data: protein x sample
    - df_labels: Sample, Label
    - categories: class-name list
    """
    category_folders = [f for f in clean_path.iterdir() if f.is_dir()]
    categories = sorted([f.name for f in category_folders])
    if len(categories) == 0:
        raise ValueError(f"No class folder found under {clean_path}")

    category_data = {}
    all_proteins = None

    for category in categories:
        category_dir = clean_path / category
        data_file = _find_category_file(category_dir, category)

        if data_file.suffix.lower() == ".csv":
            df = pd.read_csv(data_file, index_col=0)
        else:
            df = pd.read_excel(data_file, index_col=0, engine="openpyxl")

        df = df.fillna(0)
        df.index = df.index.astype(str)

        if all_proteins is None:
            all_proteins = set(df.index.tolist())
        else:
            all_proteins |= set(df.index.tolist())

        category_data[category] = df

    all_proteins = sorted(list(all_proteins))
    merged_data = pd.DataFrame(index=all_proteins)
    sample_labels = []

    for category in categories:
        df = category_data[category].reindex(all_proteins, fill_value=0)

        renamed_columns = {}
        for col in df.columns:
            new_col = _rename_sample_column(category, col)
            renamed_columns[col] = new_col
            sample_labels.append({"Sample": new_col, "Label": category})

        df = df.rename(columns=renamed_columns)
        merged_data = pd.concat([merged_data, df], axis=1)

    df_labels = pd.DataFrame(sample_labels)
    return merged_data, df_labels, categories


def _read_human_group_df(file_path: Path):
    """
    Read files in bioinformatics/raw_data/{group}.csv format:
    - Must include the Protein IDs column
    - May include Gene names / Gene Names columns, which are ignored
    - Other columns are treated as sample intensity columns
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Human-intersection group file not found: {file_path}")

    df = pd.read_csv(file_path, encoding="utf-8-sig")
    if "Protein IDs" not in df.columns:
        raise ValueError(f"{file_path} missing required column: Protein IDs")

    drop_cols = [c for c in ["Gene names", "Gene Names"] if c in df.columns]
    value_cols = [c for c in df.columns if c not in (["Protein IDs"] + drop_cols)]
    if len(value_cols) == 0:
        raise ValueError(f"{file_path} No sample intensity columns detected")

    out = df[["Protein IDs"] + value_cols].copy()
    out["Protein IDs"] = out["Protein IDs"].astype(str).str.strip()
    out = out[out["Protein IDs"] != ""].drop_duplicates(subset=["Protein IDs"], keep="first")
    out = out.set_index("Protein IDs")

    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out


def load_human_intersection_merged_data(human_data_dir: Path, groups=("CC", "NCC")):
    """
    Read and merge human-intersection data from bioinformatics/raw_data:
    - merged_data: protein x sample(human intersection only)
    - df_labels: Sample, Label
    - categories: class-name list
    """
    categories = list(groups)
    group_frames = {}

    for group in categories:
        group_file = human_data_dir / f"{group}.csv"
        group_frames[group] = _read_human_group_df(group_file)

    # note
    all_sets = [set(df.index.tolist()) for df in group_frames.values()]
    inter_ids = set.intersection(*all_sets) if all_sets else set()
    if len(inter_ids) == 0:
        raise ValueError("Human-intersection groups have no shared proteins.")

    ref_group = categories[0]
    ref_order = group_frames[ref_group].index.tolist()
    ordered_ids = [pid for pid in ref_order if pid in inter_ids]

    merged_data = pd.DataFrame(index=ordered_ids)
    sample_labels = []

    for group in categories:
        df = group_frames[group].reindex(ordered_ids).fillna(0.0)
        renamed_columns = {}
        for col in df.columns:
            new_col = _rename_sample_column(group, col)
            renamed_columns[col] = new_col
            sample_labels.append({"Sample": new_col, "Label": group})
        df = df.rename(columns=renamed_columns)
        merged_data = pd.concat([merged_data, df], axis=1)

    df_labels = pd.DataFrame(sample_labels)
    return merged_data, df_labels, categories


def choose_group_pair(categories):
    """
    Prefer CC vs NCC; otherwise use the first two sorted classes.
    """
    if "CC" in categories and "NCC" in categories:
        return "CC", "NCC"
    if len(categories) < 2:
        raise ValueError("Fewer than two classes; differential analysis is unavailable")
    return categories[0], categories[1]


def benjamini_hochberg(p_values: np.ndarray):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    rank = np.empty_like(order)
    rank[order] = np.arange(1, n + 1)
    q = p * n / rank
    q_sorted = np.minimum.accumulate(q[order][::-1])[::-1]
    q_final = np.empty_like(q_sorted)
    q_final[order] = np.clip(q_sorted, 0, 1)
    return q_final


def compute_de_table(
    merged_data: pd.DataFrame,
    df_labels: pd.DataFrame,
    group_a: str,
    group_b: str,
    min_detect_rate: float = 0.2,
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
):
    """
    Compute differential proteins using Mann-Whitney U and BH-FDR
    """
    samples_a = df_labels.loc[df_labels["Label"] == group_a, "Sample"].tolist()
    samples_b = df_labels.loc[df_labels["Label"] == group_b, "Sample"].tolist()

    if len(samples_a) == 0 or len(samples_b) == 0:
        raise ValueError(f"Empty group samples: {group_a}={len(samples_a)}, {group_b}={len(samples_b)}")

    x_a_raw = merged_data[samples_a].to_numpy(dtype=float)
    x_b_raw = merged_data[samples_b].to_numpy(dtype=float)

    detect_a = (x_a_raw > 0).mean(axis=1)
    detect_b = (x_b_raw > 0).mean(axis=1)
    keep_mask = (detect_a >= min_detect_rate) | (detect_b >= min_detect_rate)

    proteins = merged_data.index.to_numpy()
    proteins_keep = proteins[keep_mask]

    x_a = np.log2(x_a_raw[keep_mask] + 1.0)
    x_b = np.log2(x_b_raw[keep_mask] + 1.0)

    mean_a = x_a.mean(axis=1)
    mean_b = x_b.mean(axis=1)
    log2fc = mean_a - mean_b

    pvals = np.ones(len(proteins_keep), dtype=float)
    for i in range(len(proteins_keep)):
        try:
            _, p = mannwhitneyu(x_a[i], x_b[i], alternative="two-sided")
            pvals[i] = p
        except Exception:
            pvals[i] = 1.0

    fdr = benjamini_hochberg(pvals)

    regulation = np.array(["NS"] * len(proteins_keep), dtype=object)
    up_mask = (fdr < fdr_threshold) & (log2fc >= log2fc_threshold)
    down_mask = (fdr < fdr_threshold) & (log2fc <= -log2fc_threshold)
    regulation[up_mask] = "Up"
    regulation[down_mask] = "Down"

    result = pd.DataFrame(
        {
            "Protein_ID": proteins_keep,
            f"mean_{group_a}_log2": mean_a,
            f"mean_{group_b}_log2": mean_b,
            f"log2FC_{group_a}_vs_{group_b}": log2fc,
            "p_value": pvals,
            "FDR": fdr,
            f"detect_rate_{group_a}": detect_a[keep_mask],
            f"detect_rate_{group_b}": detect_b[keep_mask],
            "regulation": regulation,
        }
    )

    result = result.sort_values(["FDR", f"log2FC_{group_a}_vs_{group_b}"], ascending=[True, False]).reset_index(drop=True)
    return result


def find_log2fc_col(df: pd.DataFrame):
    cols = [c for c in df.columns if c.startswith("log2FC_") and "_vs_" in c]
    if len(cols) == 0:
        raise ValueError("No log2FC column found in the DE table")
    return cols[0]


def parse_groups_from_log2fc_col(log2fc_col: str):
    # log2FC_CC_vs_NCC -> (CC, NCC)
    core = log2fc_col.replace("log2FC_", "", 1)
    a, b = core.split("_vs_", 1)
    return a, b
