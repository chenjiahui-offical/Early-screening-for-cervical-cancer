#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Recompute rankings and redraw SHAP results after human-protein filtering.

Notes:
1) Reuse model loading, SHAP calculation, plotting style, and output format from root shap_analysis.py
2) Filter features by UniProt Organism ID=9606 before ranking and plotting
3) Output to bioinformatics/shap_analysis_scripts/results
"""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import requests
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config  # noqa: E402
from shap_analysis import (  # noqa: E402
    PlotConfig,
    analyze_feature_importance_with_stats,
    compare_class_importance,
    compute_shap_values,
    get_gene_names,
    load_model_and_datasets,
    plot_combined_shap,
    save_results,
)


UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_BATCH_SIZE = 60
UNIPROT_TIMEOUT = 60
HUMAN_ORG_ID = "9606"


def normalize_org_id(value: object) -> str:
    """
    Normalize organism IDs to strings without decimals, e.g. 9606 / 9606.0 -> "9606".
    """
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return ""
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def _batched(items: List[str], batch_size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def query_organism_map(protein_ids: List[str]) -> Dict[str, str]:
    """
    Batch query UniProt accession to organism_id.
    """
    organism_map: Dict[str, str] = {}
    if not protein_ids:
        return organism_map

    session = requests.Session()
    total = len(protein_ids)
    done = 0

    for batch in _batched(protein_ids, UNIPROT_BATCH_SIZE):
        params = {
            "query": " OR ".join(f"(accession:{pid})" for pid in batch),
            "fields": "accession,organism_id",
            "format": "tsv",
            "size": 500,
        }
        try:
            resp = session.get(UNIPROT_SEARCH_URL, params=params, timeout=UNIPROT_TIMEOUT)
            resp.raise_for_status()

            text = resp.text.strip()
            if text:
                table = pd.read_csv(StringIO(text), sep="\t")
                for _, row in table.iterrows():
                    entry = str(row.get("Entry", "")).strip()
                    org_id = normalize_org_id(row.get("Organism (ID)", ""))
                    if entry:
                        organism_map[entry] = org_id
        except requests.HTTPError:
            # note
            for pid in batch:
                single_params = {
                    "query": f"accession:{pid}",
                    "fields": "accession,organism_id",
                    "format": "tsv",
                    "size": 5,
                }
                single_resp = session.get(UNIPROT_SEARCH_URL, params=single_params, timeout=UNIPROT_TIMEOUT)
                single_resp.raise_for_status()
                single_text = single_resp.text.strip()
                if not single_text:
                    continue
                single_table = pd.read_csv(StringIO(single_text), sep="\t")
                for _, row in single_table.iterrows():
                    entry = str(row.get("Entry", "")).strip()
                    if entry != pid:
                        continue
                    org_id = normalize_org_id(row.get("Organism (ID)", ""))
                    organism_map[entry] = org_id

        done += len(batch)
        print(f"UniProt species query progress: {done}/{total}")

    return organism_map


def load_or_build_organism_cache(protein_ids: List[str], cache_path: Path) -> Dict[str, str]:
    """
    Read/update local organism cache to reduce repeated network requests.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    organism_map: Dict[str, str] = {}

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                organism_map = {str(k): normalize_org_id(v) for k, v in cached.items()}
        except Exception:
            organism_map = {}

    missing = [pid for pid in protein_ids if pid not in organism_map]
    if missing:
        print(f"cache miss for {len(missing)} proteins; querying UniProt online.")
        organism_map.update(query_organism_map(missing))
        cache_path.write_text(
            json.dumps(dict(sorted(organism_map.items())), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Updated cache: {cache_path}")
    else:
        print(f"cache hit for all {len(protein_ids)} proteins; no online query needed.")

    return organism_map


def filter_human_features(
    gene_names: np.ndarray,
    shap_values: List[np.ndarray],
    test_samples: np.ndarray,
    organism_map: Dict[str, str],
) -> tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Keep only protein features with organism_id=9606.
    Remove features without organism information to keep a strict human-only set.
    """
    org_ids = np.array([normalize_org_id(organism_map.get(str(pid), "")) for pid in gene_names], dtype=object)
    human_mask = org_ids == HUMAN_ORG_ID

    kept = int(human_mask.sum())
    total = int(len(human_mask))
    removed = total - kept
    print(f"\nHuman filter: kept {kept}/{total}, removed {removed}")

    if kept == 0:
        raise ValueError("No features remain after human filtering; check UniProt query results or input ID format.")

    filtered_gene_names = gene_names[human_mask]
    filtered_test_samples = test_samples[:, human_mask]
    filtered_shap_values = [sv[:, human_mask] for sv in shap_values]
    return filtered_gene_names, filtered_shap_values, filtered_test_samples, human_mask


def save_filter_audit(
    output_dir: Path,
    gene_names: np.ndarray,
    organism_map: Dict[str, str],
    human_mask: np.ndarray,
    shap_values: List[np.ndarray],
    class_names: List[str],
) -> None:
    """
    Save filter audit metadata for reproducibility and reporting.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    org_ids = [normalize_org_id(organism_map.get(str(pid), "")) for pid in gene_names]
    audit_df = pd.DataFrame(
        {
            "Protein_ID": gene_names,
            "Organism_ID": org_ids,
            "Is_Human_9606": human_mask.astype(int),
        }
    )
    audit_path = output_dir / "human_filter_audit.csv"
    audit_df.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # note
    removed_idx = np.where(~human_mask)[0]
    if len(removed_idx) > 0:
        per_class_mean_abs = [np.abs(sv).mean(axis=0) for sv in shap_values]
        max_impact = np.max(np.vstack(per_class_mean_abs), axis=0)
        removed_df = pd.DataFrame(
            {
                "Protein_ID": gene_names[removed_idx],
                "Organism_ID": [org_ids[i] for i in removed_idx],
                "Max_Mean_Abs_SHAP": max_impact[removed_idx],
            }
        ).sort_values("Max_Mean_Abs_SHAP", ascending=False)
        removed_path = output_dir / "removed_nonhuman_by_shap.csv"
        removed_df.to_csv(removed_path, index=False, encoding="utf-8-sig")

    meta = {
        "human_org_id": HUMAN_ORG_ID,
        "total_features": int(len(gene_names)),
        "kept_human_features": int(human_mask.sum()),
        "removed_features": int((~human_mask).sum()),
        "class_names": class_names,
    }
    (output_dir / "human_filter_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved filter audit: {audit_path}")


def get_class_names_from_checkpoint(config: Config, model_path: Path) -> List[str]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if "class_names" in checkpoint and checkpoint["class_names"]:
        return checkpoint["class_names"]

    # note
    from dataset import get_dataloaders  # note

    _, _, norm_params = get_dataloaders(config)
    return norm_params["class_names"]


def main() -> None:
    print("=" * 70)
    print("SHAP analysis with human filtering")
    print("=" * 70)

    config = Config()
    model_path = ROOT_DIR / "checkpoints" / "best_model.pth"
    output_dir = ROOT_DIR / "bioinformatics" / "shap_analysis_scripts" / "results"
    cache_path = output_dir / "uniprot_organism_cache.json"

    # note
    n_background = None
    top_k = 15
    plot_config = PlotConfig()

    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = get_class_names_from_checkpoint(config, model_path)
    print(f"Classes: {class_names}")
    print(f"Model: {model_path}")
    print(f"Output directory: {output_dir}")

    model, train_dataset, val_dataset, device = load_model_and_datasets(config, str(model_path))
    gene_names = get_gene_names(config.train_dir)
    gene_names = np.array(gene_names, dtype=object)
    print(f"Total features: {len(gene_names)}")

    shap_values, test_samples, _, _ = compute_shap_values(
        model=model,
        background_dataset=train_dataset,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=device,
        n_background=n_background,
    )

    organism_map = load_or_build_organism_cache(gene_names.tolist(), cache_path)
    filtered_gene_names, filtered_shap_values, filtered_test_samples, human_mask = filter_human_features(
        gene_names=gene_names,
        shap_values=shap_values,
        test_samples=test_samples,
        organism_map=organism_map,
    )
    save_filter_audit(
        output_dir=output_dir,
        gene_names=gene_names,
        organism_map=organism_map,
        human_mask=human_mask,
        shap_values=shap_values,
        class_names=class_names,
    )

    importance_results = analyze_feature_importance_with_stats(
        shap_values=filtered_shap_values,
        gene_names=filtered_gene_names,
        class_names=class_names,
        top_k=top_k,
    )
    plot_combined_shap(
        shap_values=filtered_shap_values,
        test_samples=filtered_test_samples,
        gene_names=filtered_gene_names,
        class_names=class_names,
        save_dir=output_dir,
        plot_config=plot_config,
    )
    comparison = compare_class_importance(
        results=importance_results,
        class_names=class_names,
        top_k=50,
    )
    save_results(importance_results, comparison, save_dir=output_dir)

    print("\n" + "=" * 70)
    print("Done: generated human-filtered SHAP plots and results using the current style")
    print("=" * 70)


if __name__ == "__main__":
    main()
