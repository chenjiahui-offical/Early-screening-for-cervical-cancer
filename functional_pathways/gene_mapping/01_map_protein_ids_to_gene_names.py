#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parents[3]
CC_INPUT = BASE_DIR / "bioinformatics" / "raw_data" / "CC.csv"
NCC_INPUT = BASE_DIR / "bioinformatics" / "raw_data" / "NCC.csv"
LOCAL_MAPPING_INPUT = BASE_DIR / "dataset" / "origin" / "cervical_cancer_protein_gene_mapping.csv"
OUTPUT_DIR = Path(__file__).resolve().parent

CC_OUTPUT = OUTPUT_DIR / "CC_mapped_gene_names.csv"
NCC_OUTPUT = OUTPUT_DIR / "NCC_mapped_gene_names.csv"
MERGED_MAPPING_OUTPUT = OUTPUT_DIR / "protein_id_to_gene_names_mapping.csv"

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_BATCH_SIZE = 80
UNIPROT_TIMEOUT = 60


def sanitize_id(value: object) -> str:
    return str(value).strip()


def choose_gene_name(primary: object, all_names: object) -> str:
    primary_str = "" if pd.isna(primary) else str(primary).strip()
    if primary_str:
        return primary_str
    names_str = "" if pd.isna(all_names) else str(all_names).strip()
    if not names_str:
        return ""
    return names_str.split()[0]


def batched(items: List[str], batch_size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def query_uniprot_gene_names(protein_ids: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}

    for group in batched(protein_ids, UNIPROT_BATCH_SIZE):
        query = " OR ".join(f"(accession:{pid})" for pid in group)
        params = {
            "query": query,
            "fields": "accession,gene_primary,gene_names",
            "format": "tsv",
            "size": 500,
        }
        response = requests.get(UNIPROT_SEARCH_URL, params=params, timeout=UNIPROT_TIMEOUT)
        response.raise_for_status()

        text = response.text.strip()
        if not text:
            continue

        table = pd.read_csv(StringIO(text), sep="\t")
        if table.empty:
            continue

        for _, row in table.iterrows():
            protein_id = sanitize_id(row.get("Entry", ""))
            gene_name = choose_gene_name(row.get("Gene Names (primary)"), row.get("Gene Names"))
            if protein_id and gene_name:
                mapping[protein_id] = gene_name

    return mapping


def insert_gene_names_column(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    gene_names = out["Protein IDs"].map(lambda x: mapping.get(sanitize_id(x), "")).astype(str)
    # Use Gene Names as the unified output column name
    if "Gene Names" in out.columns:
        out = out.drop(columns=["Gene Names"])
    if "Gene names" in out.columns:
        out = out.drop(columns=["Gene names"])
    insert_idx = out.columns.get_loc("Protein IDs") + 1
    out.insert(insert_idx, "Gene Names", gene_names)
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cc_df = pd.read_csv(CC_INPUT, encoding="utf-8-sig")
    ncc_df = pd.read_csv(NCC_INPUT, encoding="utf-8-sig")

    if "Protein IDs" not in cc_df.columns or "Protein IDs" not in ncc_df.columns:
        raise ValueError("Input file is missing Protein IDs; run bioinformatics/raw_data/01_build_human_intersection_cc_ncc.py first")

    # Prefer gene names already present in input files
    local_mapping: Dict[str, str] = {}
    for df in (cc_df, ncc_df):
        gene_col = "Gene Names" if "Gene Names" in df.columns else ("Gene names" if "Gene names" in df.columns else None)
        if gene_col is None:
            continue
        tmp = df[["Protein IDs", gene_col]].copy()
        tmp["Protein IDs"] = tmp["Protein IDs"].map(sanitize_id)
        tmp[gene_col] = tmp[gene_col].fillna("").astype(str).str.strip()
        for pid, gname in zip(tmp["Protein IDs"], tmp[gene_col]):
            if pid and gname:
                local_mapping[pid] = gname

    # Use origin mapping as a fallback
    if LOCAL_MAPPING_INPUT.exists():
        local_map_df = pd.read_csv(LOCAL_MAPPING_INPUT)
        if "Protein IDs" in local_map_df.columns:
            local_map_df["Protein IDs"] = local_map_df["Protein IDs"].map(sanitize_id)
            gene_col = "Gene names" if "Gene names" in local_map_df.columns else ("Gene Names" if "Gene Names" in local_map_df.columns else None)
            if gene_col is not None:
                local_map_df[gene_col] = local_map_df[gene_col].fillna("").astype(str).str.strip()
                for pid, gname in zip(local_map_df["Protein IDs"], local_map_df[gene_col]):
                    if pid and gname and pid not in local_mapping:
                        local_mapping[pid] = gname

    all_ids = set(cc_df["Protein IDs"].map(sanitize_id)) | set(ncc_df["Protein IDs"].map(sanitize_id))
    missing_ids = sorted(pid for pid in all_ids if pid and pid not in local_mapping)

    remote_mapping: Dict[str, str] = {}
    if missing_ids:
        remote_mapping = query_uniprot_gene_names(missing_ids)

    merged_mapping = dict(local_mapping)
    merged_mapping.update(remote_mapping)

    cc_out = insert_gene_names_column(cc_df, merged_mapping)
    ncc_out = insert_gene_names_column(ncc_df, merged_mapping)

    cc_out.to_csv(CC_OUTPUT, index=False, encoding="utf-8-sig")
    ncc_out.to_csv(NCC_OUTPUT, index=False, encoding="utf-8-sig")

    merged_mapping_df = pd.DataFrame(
        sorted(merged_mapping.items()),
        columns=["Protein IDs", "Gene Names"],
    )
    merged_mapping_df.to_csv(MERGED_MAPPING_OUTPUT, index=False, encoding="utf-8-sig")

    cc_covered = int((cc_out["Gene Names"] != "").sum())
    ncc_covered = int((ncc_out["Gene Names"] != "").sum())

    print(f"CC: {cc_covered}/{len(cc_out)} mapped")
    print(f"NCC: {ncc_covered}/{len(ncc_out)} mapped")
    print(f"Missing IDs queried from UniProt: {len(missing_ids)}")
    print(f"UniProt returned mappings: {len(remote_mapping)}")
    print(f"Total mapping size: {len(merged_mapping)}")
    print(f"Saved: {CC_OUTPUT}")
    print(f"Saved: {NCC_OUTPUT}")
    print(f"Saved: {MERGED_MAPPING_OUTPUT}")


if __name__ == "__main__":
    main()
