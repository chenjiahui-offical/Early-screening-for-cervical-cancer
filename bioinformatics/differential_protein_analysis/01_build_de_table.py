"""
Step 1: build differential protein result table without plotting
Outputs:
- bioinformatics/differential_protein_analysis/DE_proteins.csv
- bioinformatics/differential_protein_analysis/DE_summary.json
"""

import json
import sys
from pathlib import Path

import numpy as np

if "." not in sys.path:
    sys.path.insert(0, ".")
if "bioinformatics/differential_protein_analysis" not in sys.path:
    sys.path.insert(0, "bioinformatics/differential_protein_analysis")

from de_utils import choose_group_pair, compute_de_table, load_human_intersection_merged_data  # noqa: E402


HUMAN_DATA_PATH = Path("bioinformatics/raw_data")
OUT_DIR = Path("bioinformatics/differential_protein_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "DE_proteins.csv"
OUT_JSON = OUT_DIR / "DE_summary.json"

# note
MIN_DETECT_RATE = 0.20
FDR_THRESHOLD = 0.05
LOG2FC_THRESHOLD = 1.0


def main():
    merged_data, df_labels, categories = load_human_intersection_merged_data(HUMAN_DATA_PATH)
    group_a, group_b = choose_group_pair(categories)

    de_table = compute_de_table(
        merged_data=merged_data,
        df_labels=df_labels,
        group_a=group_a,
        group_b=group_b,
        min_detect_rate=MIN_DETECT_RATE,
        fdr_threshold=FDR_THRESHOLD,
        log2fc_threshold=LOG2FC_THRESHOLD,
    )
    de_table.to_csv(OUT_CSV, index=False, encoding="utf-8")

    log2fc_col = f"log2FC_{group_a}_vs_{group_b}"
    up_n = int(np.sum(de_table["regulation"] == "Up"))
    down_n = int(np.sum(de_table["regulation"] == "Down"))
    ns_n = int(np.sum(de_table["regulation"] == "NS"))

    summary = {
        "groups": {"group_a": group_a, "group_b": group_b},
        "thresholds": {
            "min_detect_rate": MIN_DETECT_RATE,
            "fdr_threshold": FDR_THRESHOLD,
            "log2fc_threshold": LOG2FC_THRESHOLD,
            "log2fc_definition": f"{group_a} - {group_b}",
        },
        "dataset": {
            "categories": categories,
            "total_proteins_merged": int(merged_data.shape[0]),
            "total_samples_merged": int(merged_data.shape[1]),
            "samples_group_a": int(np.sum(df_labels["Label"] == group_a)),
            "samples_group_b": int(np.sum(df_labels["Label"] == group_b)),
        },
        "de_result": {
            "proteins_after_filter": int(len(de_table)),
            "up_n": up_n,
            "down_n": down_n,
            "ns_n": ns_n,
            "top10_by_fdr": de_table.loc[:9, ["Protein_ID", log2fc_col, "FDR"]].to_dict(orient="records"),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved: {OUT_CSV}")
    print(f"Saved: {OUT_JSON}")
    print(f"Group: {group_a} vs {group_b}")
    print(f"Results: Up={up_n}, Down={down_n}, NS={ns_n}")


if __name__ == "__main__":
    main()
