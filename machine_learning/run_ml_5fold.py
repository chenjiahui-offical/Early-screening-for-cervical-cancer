import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def to_builtin(obj):
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def read_split(split_dir: Path):
    data_path = split_dir / "data.csv"
    labels_path = split_dir / "labels.csv"
    if not data_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"missing data.csv or labels.csv in: {split_dir}")

    data_df = pd.read_csv(data_path, index_col=0)
    labels_df = pd.read_csv(labels_path)

    sample_names = []
    label_names = []
    for _, row in labels_df.iterrows():
        sample = str(row["Sample"])
        label = str(row["Label"])
        if sample in data_df.columns:
            sample_names.append(sample)
            label_names.append(label)

    if not sample_names:
        raise ValueError(f"no valid sample found in {split_dir}")

    return data_df, sample_names, label_names


def build_matrix(data_df: pd.DataFrame, sample_names, protein_order):
    aligned = data_df.reindex(protein_order).fillna(0.0)
    return aligned[sample_names].T.to_numpy(dtype=np.float32)


def encode_labels(labels, class_to_idx, split_name):
    unknown = sorted({x for x in labels if x not in class_to_idx})
    if unknown:
        raise ValueError(f"{split_name} has labels outside train classes: {unknown}")
    return np.array([class_to_idx[x] for x in labels], dtype=np.int64)


def collect_intersection_proteins(source_dir: Path):
    csv_files = sorted(source_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no csv found in source dir: {source_dir}")

    intersection = None
    file_protein_counts = {}
    for csv_file in csv_files:
        df_ids = pd.read_csv(csv_file, usecols=[0], dtype=str)
        ids = set(df_ids.iloc[:, 0].dropna().astype(str).str.strip().tolist())
        file_protein_counts[csv_file.name] = len(ids)
        if intersection is None:
            intersection = ids
        else:
            intersection = intersection.intersection(ids)

    intersection = intersection or set()
    if len(intersection) == 0:
        raise ValueError(f"no intersection proteins found in: {source_dir}")

    return intersection, file_protein_counts


def fit_preprocess_from_train(x_train, zero_threshold=0.4):
    # note
    zero_ratio = (x_train == 0).mean(axis=0)
    keep_mask = zero_ratio <= zero_threshold
    if int(keep_mask.sum()) == 0:
        raise ValueError("all features were dropped by zero filter")

    # log10(x+1)
    x_train_kept = x_train[:, keep_mask]
    x_train_log = np.log10(x_train_kept + 1.0)

    # note
    mean = x_train_log.mean(axis=0).astype(np.float32)
    std = x_train_log.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    return keep_mask, mean, std


def apply_preprocess(x, keep_mask, mean, std):
    x = x[:, keep_mask]
    x = np.log10(x + 1.0)
    x = (x - mean) / std
    return x


def evaluate_split(model, x, y, class_names):
    y_pred = model.predict(x)
    probs = get_probs(model, x)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y, y_pred, average="macro", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "confusion_matrix": confusion_matrix(
            y, y_pred, labels=list(range(len(class_names)))
        ).tolist(),
        "classification_report": classification_report(
            y,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }
    if len(class_names) == 2:
        if probs.ndim == 2 and probs.shape[1] >= 2 and len(np.unique(y)) >= 2:
            fpr, tpr, _ = roc_curve(y, probs[:, 1])
            metrics["roc_auc"] = float(auc(fpr, tpr))
        else:
            metrics["roc_auc"] = None
    else:
        y_bin = label_binarize(y, classes=list(range(len(class_names))))
        valid_auc = []
        for i in range(len(class_names)):
            if len(np.unique(y_bin[:, i])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            valid_auc.append(float(auc(fpr, tpr)))
        metrics["roc_auc_macro"] = float(np.mean(valid_auc)) if valid_auc else None

    return metrics, y_pred, probs


def summarize_folds(folds):
    summary = {}
    split_names = list(folds[0]["metrics"].keys())

    for split in split_names:
        summary[split] = {}
        metric_keys = [
            "accuracy",
            "f1_macro",
            "precision_macro",
            "recall_macro",
        ]
        for key in metric_keys:
            values = [float(f["metrics"][split][key]) for f in folds]
            summary[split][key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=0)),
            }
    return summary


MODEL_ABBR = {
    "logistic_regression": "LR",
    "svm_rbf": "SVM",
    "knn_5": "KNN",
    "decision_tree": "DT",
    "gaussian_nb": "GNB",
    "random_forest": "RF",
    "gradient_boosting": "GBDT",
}


def get_probs(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    raise ValueError(
        f"{type(model).__name__} does not support predict_proba. "
        "Cannot draw ROC/AUC with evaluate.py-consistent logic."
    )


def plot_confusion_matrix(cm, class_names, title, png_path, svg_path):
    # note
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 12

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_title(title, fontweight="bold", fontsize=14)
    ax.set_ylabel("True Label", fontweight="bold", fontsize=14)
    ax.set_xlabel("Predicted Label", fontweight="bold", fontsize=14)
    ax.set_xticklabels(class_names, rotation=0)
    ax.set_yticklabels(class_names, rotation=0)

    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close()


def plot_roc_curve(y_true, probs, class_names, title, png_path, svg_path):
    # note
    y_true = np.array(y_true)
    probs = np.array(probs)
    num_classes = len(class_names)

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.linewidth"] = 1.5
    # note
    plt.rcParams["path.simplify"] = False

    fig, ax = plt.subplots(figsize=(7, 6))

    if num_classes == 2:
        if probs.ndim != 2 or probs.shape[1] < 2 or len(np.unique(y_true)) < 2:
            auc_scores = {"overall": None}
        else:
            fpr, tpr, _ = roc_curve(y_true, probs[:, 1], drop_intermediate=False)
            roc_auc = auc(fpr, tpr)
            ax.step(
                fpr,
                tpr,
                where="post",
                color="#3498DB",
                linewidth=2.5,
                label=f"ROC Curve (AUC = {roc_auc:.3f})",
            )
            auc_scores = {"overall": float(roc_auc)}
    else:
        colors = plt.cm.Set2(np.linspace(0, 1, num_classes))
        auc_scores = {}
        y_bin = label_binarize(y_true, classes=range(num_classes))
        valid_auc_values = []

        for i, (class_name, color) in enumerate(zip(class_names, colors)):
            if len(np.unique(y_bin[:, i])) < 2:
                auc_scores[class_name] = None
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i], drop_intermediate=False)
            roc_auc = auc(fpr, tpr)
            auc_scores[class_name] = float(roc_auc)
            valid_auc_values.append(roc_auc)
            ax.step(
                fpr,
                tpr,
                where="post",
                color=color,
                linewidth=2.5,
                label=f"{class_name} (AUC = {roc_auc:.3f})",
            )

        auc_scores["macro_avg"] = float(np.mean(valid_auc_values)) if valid_auc_values else None

    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1.5,
        alpha=0.5,
        label="Random Classifier",
    )
    ax.set_title(title, fontweight="bold", fontsize=14)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontweight="bold", fontsize=14)
    ax.set_ylabel("True Positive Rate", fontweight="bold", fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)
    ax.set_xticks(np.arange(0, 1.1, 0.2))
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.legend(
        loc="lower right",
        frameon=True,
        fancybox=False,
        edgecolor="black",
        fontsize=11,
        framealpha=0.95,
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close()
    return auc_scores


def save_round_plots(fold_dir, round_name, class_names, y_true, y_pred, probs, title):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_png = fold_dir / f"confusion_matrix_{round_name}.png"
    cm_svg = fold_dir / f"confusion_matrix_{round_name}.svg"
    roc_png = fold_dir / f"roc_curve_{round_name}.png"
    roc_svg = fold_dir / f"roc_curve_{round_name}.svg"

    plot_confusion_matrix(cm, class_names, title, cm_png, cm_svg)
    return plot_roc_curve(y_true, probs, class_names, title, roc_png, roc_svg)

def get_model_builders(seed):
    # note
    return {
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=seed),
        "svm_rbf": lambda: SVC(kernel="rbf", probability=True, random_state=seed),
        "knn_5": lambda: KNeighborsClassifier(n_neighbors=5),
        "decision_tree": lambda: DecisionTreeClassifier(random_state=seed),
        "gaussian_nb": lambda: GaussianNB(),
        "random_forest": lambda: RandomForestClassifier(random_state=seed, n_jobs=-1),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=seed),
    }


def run_model(
    model_name,
    model_builder,
    dataset_root,
    base_test_dir,
    mixed_test_dir,
    output_root,
    fold_count,
    zero_threshold,
    common_proteins,
):
    print(f"\n==== {model_name} ====")
    model_dir = output_root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    test_df, test_samples, test_labels = read_split(base_test_dir)
    has_mixed_test = mixed_test_dir is not None and mixed_test_dir.exists()
    if has_mixed_test:
        mixed_test_df, mixed_test_samples, mixed_test_labels = read_split(mixed_test_dir)

    folds = []
    class_names_ref = None

    for i in range(1, fold_count + 1):
        fold_root = dataset_root / f"fold_{i}"
        train_df, train_samples, train_labels = read_split(fold_root / "train")
        val_df, val_samples, val_labels = read_split(fold_root / "val")

        class_names = sorted(set(train_labels))
        class_to_idx = {c: idx for idx, c in enumerate(class_names)}
        y_train = encode_labels(train_labels, class_to_idx, f"fold_{i}/train")
        y_val = encode_labels(val_labels, class_to_idx, f"fold_{i}/val")
        y_test_original = encode_labels(test_labels, class_to_idx, "test_original")
        if has_mixed_test:
            y_test_mixed = encode_labels(mixed_test_labels, class_to_idx, "test_mixed")

        if class_names_ref is None:
            class_names_ref = class_names

        proteins_all = train_df.index.astype(str).tolist()
        proteins = [p for p in proteins_all if p in common_proteins]
        if not proteins:
            raise ValueError(
                f"fold_{i}: no protein left after intersection filter with source files"
            )

        x_train_raw = build_matrix(train_df, train_samples, proteins)
        x_val_raw = build_matrix(val_df, val_samples, proteins)
        x_test_original_raw = build_matrix(test_df, test_samples, proteins)
        if has_mixed_test:
            x_test_mixed_raw = build_matrix(mixed_test_df, mixed_test_samples, proteins)

        keep_mask, mean, std = fit_preprocess_from_train(
            x_train_raw, zero_threshold=zero_threshold
        )
        x_train = apply_preprocess(x_train_raw, keep_mask, mean, std)
        x_val = apply_preprocess(x_val_raw, keep_mask, mean, std)
        x_test_original = apply_preprocess(x_test_original_raw, keep_mask, mean, std)
        if has_mixed_test:
            x_test_mixed = apply_preprocess(x_test_mixed_raw, keep_mask, mean, std)

        model = model_builder()
        model.fit(x_train, y_train)

        model_abbr = MODEL_ABBR.get(model_name, model_name.upper())

        val_metrics, _, _ = evaluate_split(model, x_val, y_val, class_names)
        test_original_metrics, y_pred_original, probs_original = evaluate_split(
            model, x_test_original, y_test_original, class_names
        )

        fold_result = {
            "fold": i,
            "class_names": class_names,
            "feature_stats": {
                "original_features": int(len(proteins_all)),
                "after_source_intersection": int(len(proteins)),
                "kept_features": int(keep_mask.sum()),
                "dropped_by_intersection": int(len(proteins_all) - len(proteins)),
                "dropped_by_zero_filter": int(len(proteins) - int(keep_mask.sum())),
            },
            "metrics": {
                "val": to_builtin(val_metrics),
                "test_original": to_builtin(test_original_metrics),
            },
        }

        fold_dir = model_dir / f"fold_{i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_result["metrics"]["test_original"]["auc_scores"] = to_builtin(
            save_round_plots(
                fold_dir=fold_dir,
                round_name="test_original",
                class_names=class_names,
                y_true=y_test_original,
                y_pred=y_pred_original,
                probs=probs_original,
                title=model_abbr,
            )
        )

        if has_mixed_test:
            test_mixed_metrics, y_pred_mixed, probs_mixed = evaluate_split(
                model, x_test_mixed, y_test_mixed, class_names
            )
            fold_result["metrics"]["test_mixed"] = to_builtin(test_mixed_metrics)
            fold_result["metrics"]["test_mixed"]["auc_scores"] = to_builtin(
                save_round_plots(
                    fold_dir=fold_dir,
                    round_name="test_mixed",
                    class_names=class_names,
                    y_true=y_test_mixed,
                    y_pred=y_pred_mixed,
                    probs=probs_mixed,
                    title=model_abbr,
                )
            )
        folds.append(fold_result)

        with open(fold_dir / f"fold_{i}.json", "w", encoding="utf-8") as f:
            json.dump(to_builtin(fold_result), f, ensure_ascii=False, indent=2)

        print(
            f"fold_{i}: "
            f"val_f1={fold_result['metrics']['val']['f1_macro']:.4f}, "
            f"test_original_f1={fold_result['metrics']['test_original']['f1_macro']:.4f}"
        )
        if has_mixed_test:
            print(
                f"        test_mixed_f1={fold_result['metrics']['test_mixed']['f1_macro']:.4f}"
            )

    model_result = {
        "model": model_name,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fold_count": fold_count,
        "preprocessing": {
            "source_intersection": "use intersection proteins from source files",
            "zero_filter": f"drop feature if zero_ratio > {zero_threshold}",
            "log_transform": "log10(x+1)",
            "normalization": "z-score with train stats in each fold",
        },
        "test_sets": {
            "test_original": str(base_test_dir),
            "test_mixed": str(mixed_test_dir) if has_mixed_test else None,
        },
        "class_names": class_names_ref,
        "summary": summarize_folds(folds),
        "folds": folds,
    }

    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_builtin(model_result), f, ensure_ascii=False, indent=2)
    return model_result


def build_leaderboard(model_results):
    rows = []
    for r in model_results:
        row = {
            "model": r["model"],
            "val_f1_macro_mean": r["summary"]["val"]["f1_macro"]["mean"],
            "val_f1_macro_std": r["summary"]["val"]["f1_macro"]["std"],
            "test_original_f1_macro_mean": r["summary"]["test_original"]["f1_macro"]["mean"],
            "test_original_f1_macro_std": r["summary"]["test_original"]["f1_macro"]["std"],
            "val_accuracy_mean": r["summary"]["val"]["accuracy"]["mean"],
            "test_original_accuracy_mean": r["summary"]["test_original"]["accuracy"]["mean"],
        }
        if "test_mixed" in r["summary"]:
            row["test_mixed_f1_macro_mean"] = r["summary"]["test_mixed"]["f1_macro"]["mean"]
            row["test_mixed_f1_macro_std"] = r["summary"]["test_mixed"]["f1_macro"]["std"]
            row["test_mixed_accuracy_mean"] = r["summary"]["test_mixed"]["accuracy"]["mean"]
        rows.append(row)
    rows.sort(key=lambda x: -x["val_f1_macro_mean"])
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Simple 5-fold ML benchmark")
    parser.add_argument("--dataset-root", type=str, default="dataset")
    parser.add_argument("--output-root", type=str, default="machine_learning")
    parser.add_argument("--base-test-dir", type=str, default="dataset/test")
    parser.add_argument(
        "--mixed-test-dir",
        type=str,
        default="dataset/test/other_cancers/mixed_crc_pc_tc_as_ncc/mixed_testset",
    )
    parser.add_argument("--source-dir", type=str, default="bioinformatics/batch_processing/before_processing")
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--zero-threshold", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="comma-separated model names or all",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    base_test_dir = Path(args.base_test_dir)
    mixed_test_dir = Path(args.mixed_test_dir)
    output_root = Path(args.output_root)
    source_dir = Path(args.source_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    common_proteins, per_file_counts = collect_intersection_proteins(source_dir)

    builders = get_model_builders(args.seed)
    if args.models.strip().lower() == "all":
        selected = list(builders.keys())
    else:
        selected = [x.strip() for x in args.models.split(",") if x.strip()]
        unknown = [x for x in selected if x not in builders]
        if unknown:
            raise ValueError(f"unknown models: {unknown}")

    print(f"selected models: {selected}")
    print(f"fold count: {args.fold_count}")
    print(f"zero threshold: {args.zero_threshold}")
    print(f"source dir: {source_dir}")
    print(f"source file count: {len(per_file_counts)}")
    print(f"intersection proteins: {len(common_proteins)}")
    print(f"base test dir: {base_test_dir}")
    if mixed_test_dir.exists():
        print(f"mixed test dir: {mixed_test_dir}")
    else:
        print(f"mixed test dir not found, skip mixed evaluation: {mixed_test_dir}")
        mixed_test_dir = None

    model_results = []
    for name in selected:
        result = run_model(
            model_name=name,
            model_builder=builders[name],
            dataset_root=dataset_root,
            base_test_dir=base_test_dir,
            mixed_test_dir=mixed_test_dir,
            output_root=output_root,
            fold_count=args.fold_count,
            zero_threshold=args.zero_threshold,
            common_proteins=common_proteins,
        )
        model_results.append(result)

    leaderboard = build_leaderboard(model_results)
    with open(output_root / "leaderboard.json", "w", encoding="utf-8") as f:
        json.dump(to_builtin(leaderboard), f, ensure_ascii=False, indent=2)

    source_summary = {
        "source_dir": str(source_dir),
        "source_file_count": len(per_file_counts),
        "intersection_protein_count": len(common_proteins),
        "protein_count_per_file": per_file_counts,
    }
    with open(output_root / "source_intersection_summary.json", "w", encoding="utf-8") as f:
        json.dump(to_builtin(source_summary), f, ensure_ascii=False, indent=2)

    print(f"\nleaderboard saved: {output_root / 'leaderboard.json'}")


if __name__ == "__main__":
    main()
