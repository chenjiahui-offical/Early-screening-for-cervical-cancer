"""
Embedding comparison before and after training (training set):
- Before: model input features after training-matched preprocessing
- After:  model-learned embeddings before the classifier head

Outputs two separate plots using bioinformatics/plot_style_config.py.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Ellipse
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

# note
if "." not in sys.path:
    sys.path.insert(0, ".")
if "bioinformatics" not in sys.path:
    sys.path.insert(0, "bioinformatics")

from config import Config  # noqa: E402
from dataset import GeneExpressionDataset  # noqa: E402
from model import AttentionCNNClassifier  # noqa: E402

# note
from plot_style_config import GLOBAL_STYLE, ACADEMIC_STYLE, EXPORT_STYLE  # noqa: E402


OUT_DIR = Path("bioinformatics") / "training_embedding_compare"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_BEFORE_PNG = OUT_DIR / "train_tsne_before_input.png"
OUT_BEFORE_SVG = OUT_DIR / "train_tsne_before_input.svg"
OUT_AFTER_PNG = OUT_DIR / "train_tsne_after_embedding.png"
OUT_AFTER_SVG = OUT_DIR / "train_tsne_after_embedding.svg"
OUT_STATS_JSON = OUT_DIR / "train_tsne_before_after_stats.json"


def apply_paper_style():
    plt.rcParams["font.family"] = GLOBAL_STYLE["font_family"]
    plt.rcParams["font.size"] = GLOBAL_STYLE["base_font_size"]
    plt.rcParams["axes.linewidth"] = GLOBAL_STYLE["axes_linewidth"]


def style_axis(ax, xlab, ylab):
    ax.set_xlabel(
        xlab,
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
    )
    ax.set_ylabel(
        ylab,
        fontweight=ACADEMIC_STYLE["axis_title_font_weight"],
        fontsize=ACADEMIC_STYLE["axis_title_font_size"],
    )
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=ACADEMIC_STYLE["tick_label_font_size"],
        width=ACADEMIC_STYLE["axis_and_tick_linewidth"],
        length=ACADEMIC_STYLE["tick_length"],
    )
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight(ACADEMIC_STYLE["tick_label_font_weight"])
    ax.grid(
        True,
        alpha=ACADEMIC_STYLE["grid_alpha"],
        linestyle=ACADEMIC_STYLE["grid_linestyle"],
        linewidth=ACADEMIC_STYLE["grid_linewidth"],
    )
    for spine in ax.spines.values():
        spine.set_linewidth(ACADEMIC_STYLE["axis_and_tick_linewidth"])


def load_model_and_train_dataset(checkpoint_path: Path):
    config = Config()
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # note
    if "config" in checkpoint and checkpoint["config"]:
        for k, v in checkpoint["config"].items():
            if hasattr(config, k):
                setattr(config, k, v)

    normalization_params = checkpoint.get("normalization_params", {})
    norm_mean = normalization_params.get("mean", None)
    norm_std = normalization_params.get("std", None)
    use_log = normalization_params.get("use_log_transform", config.use_log_transform)
    normalize = normalization_params.get("normalize_data", config.normalize_data)

    train_dataset = GeneExpressionDataset(
        config.train_dir,
        use_log=use_log,
        normalize=normalize,
        augment=False,
        noise_std=0.0,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    class_names = checkpoint.get("class_names", train_dataset.class_names)
    num_classes = checkpoint.get("num_classes", len(class_names))

    config.input_dim = train_dataset.samples.shape[1]
    config.num_classes = num_classes

    model = AttentionCNNClassifier(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, train_dataset, class_names, device, config


def load_raw_train_intensity_features(train_dir: str, label_to_idx: dict):
    """
    Read raw training intensities without log transform or normalization as Before features.
    Follow labels.csv order and match the data-loader sample order.
    """
    train_dir_path = Path(train_dir)
    data_file = train_dir_path / "data.csv"
    labels_file = train_dir_path / "labels.csv"

    if not data_file.exists():
        raise FileNotFoundError(f"Raw training data not found: {data_file}")
    if not labels_file.exists():
        raise FileNotFoundError(f"Training labels not found: {labels_file}")

    df_data = pd.read_csv(data_file, index_col=0)
    df_labels = pd.read_csv(labels_file)

    raw_features = []
    labels_idx = []
    sample_names = []

    for _, row in df_labels.iterrows():
        sample_name = row["Sample"]
        label_name = row["Label"]

        if sample_name not in df_data.columns:
            continue
        if label_name not in label_to_idx:
            continue

        raw_features.append(df_data[sample_name].values.astype(np.float32))
        labels_idx.append(label_to_idx[label_name])
        sample_names.append(sample_name)

    if len(raw_features) == 0:
        raise ValueError("No valid raw samples were read from the training set; check data.csv and labels.csv.")

    return np.array(raw_features), np.array(labels_idx), sample_names


def extract_embeddings(model, dataset, device, batch_size=64):
    """Extract embeddings before the classifier head."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    embs = []

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)

            # note
            x, _ = model.grouping(x)
            x = model.ln1(x)
            attn_out, _ = model.intra_group_attention(x)
            x = model.ln2(x + attn_out)
            x = x.transpose(1, 2)
            for cnn_block in model.cnn_blocks:
                x = cnn_block(x)
            x = model.gap(x).squeeze(-1)  # (batch, embedding_dim)

            embs.append(x.cpu().numpy())

    return np.concatenate(embs, axis=0)


def run_tsne(x: np.ndarray, random_state=42):
    n_samples = x.shape[0]
    perplexity = min(30, max(5, (n_samples - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    )
    emb2d = tsne.fit_transform(x)
    return emb2d, perplexity


def _add_class_ellipse(ax, pts2d: np.ndarray, color, n_std=2.0):
    """
    Fit a covariance ellipse for one class point cloud.
    - face alpha: 0.5
    - edge alpha: 1.0
    """
    if pts2d.shape[0] < 3:
        return

    cov = np.cov(pts2d, rowvar=False)
    if cov.shape != (2, 2):
        return
    if not np.all(np.isfinite(cov)):
        return

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # note
    if eigvals[0] <= 0 or eigvals[1] <= 0:
        return

    center = pts2d.mean(axis=0)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width = 2.0 * n_std * np.sqrt(eigvals[0])
    height = 2.0 * n_std * np.sqrt(eigvals[1])

    # note
    face_rgba = (color[0], color[1], color[2], 0.3)
    edge_rgba = (color[0], color[1], color[2], 1.0)

    ell = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        facecolor=face_rgba,
        edgecolor=edge_rgba,
        linewidth=ACADEMIC_STYLE.get("legend_frame_linewidth", 1.0),
        zorder=1,
    )
    ax.add_patch(ell)


def plot_single_tsne(
    emb2d,
    labels,
    class_names,
    title,
    out_png: Path,
    out_svg: Path,
    add_ellipses: bool = False,
):
    fig, ax = plt.subplots(
        figsize=(ACADEMIC_STYLE["figure_width"], ACADEMIC_STYLE["figure_height"])
    )

    uniq = sorted(np.unique(labels).tolist())
    cmap = plt.get_cmap("tab10", max(3, len(uniq)))

    class_points = []
    for i, cls_idx in enumerate(uniq):
        idx = np.where(labels == cls_idx)[0]
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f"Class {cls_idx}"
        cls_color = cmap(i)
        pts = emb2d[idx]
        class_points.append((pts, cls_color))
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=ACADEMIC_STYLE["scatter_size"],
            c=[cls_color],
            label=cls_name,
            alpha=ACADEMIC_STYLE["scatter_alpha"],
            edgecolors=ACADEMIC_STYLE["scatter_edgecolor"],
            linewidths=ACADEMIC_STYLE["scatter_edgewidth"],
            zorder=2,
        )

    if add_ellipses:
        for pts, color in class_points:
            _add_class_ellipse(ax, pts, color, n_std=2.0)

    style_axis(ax, "t-SNE1", "t-SNE2")
    ax.set_title(
        title,
        fontweight=ACADEMIC_STYLE["title_font_weight"],
        fontsize=ACADEMIC_STYLE["title_font_size"],
    )

    legend = ax.legend(
        loc=ACADEMIC_STYLE["legend_loc"],
        ncol=ACADEMIC_STYLE["legend_ncol"],
        frameon=ACADEMIC_STYLE["legend_frame_on"],
        fancybox=False,
        edgecolor=ACADEMIC_STYLE.get("legend_edgecolor", "black"),
        fontsize=ACADEMIC_STYLE["legend_font_size"],
        framealpha=ACADEMIC_STYLE["legend_frame_alpha"],
    )
    if legend.get_frame() is not None:
        legend.get_frame().set_linewidth(ACADEMIC_STYLE.get("legend_frame_linewidth", 1.0))
    for text in legend.get_texts():
        text.set_fontweight(ACADEMIC_STYLE["legend_font_weight"])

    plt.tight_layout()
    plt.savefig(
        out_png,
        dpi=EXPORT_STYLE["dpi"],
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.savefig(
        out_svg,
        format="svg",
        bbox_inches="tight",
        facecolor=EXPORT_STYLE["facecolor"],
    )
    plt.close()


def main():
    apply_paper_style()

    checkpoint_path = Path("checkpoints") / "best_model.pth"
    model, train_dataset, class_names, device, config = load_model_and_train_dataset(checkpoint_path)

    # note
    before_features, raw_labels, raw_sample_names = load_raw_train_intensity_features(
        config.train_dir, train_dataset.label_to_idx
    )

    # note
    after_features = extract_embeddings(model, train_dataset, device)  # note

    # note
    if len(before_features) != len(after_features):
        raise ValueError(
            f"BeforeSamples({len(before_features)}) and AfterSamples({len(after_features)})mismatch, "
            "Check training-set sample alignment."
        )
    if len(raw_labels) != len(train_dataset.labels) or not np.array_equal(
        raw_labels.astype(int), train_dataset.labels.astype(int)
    ):
        raise ValueError("Raw-intensity label order does not match model input order; check labels.csv and data loading order.")

    labels = raw_labels.astype(int)

    before_2d, perplexity_before = run_tsne(before_features, random_state=42)
    after_2d, perplexity_after = run_tsne(after_features, random_state=42)

    plot_single_tsne(
        before_2d,
        labels,
        class_names,
        title="Train Set Before Training",
        out_png=OUT_BEFORE_PNG,
        out_svg=OUT_BEFORE_SVG,
        add_ellipses=False,
    )
    plot_single_tsne(
        after_2d,
        labels,
        class_names,
        title="Train Set After Training",
        out_png=OUT_AFTER_PNG,
        out_svg=OUT_AFTER_SVG,
        add_ellipses=True,
    )

    stats = {
        "n_samples": int(len(train_dataset)),
        "class_names": class_names,
        "class_distribution": {
            class_names[i] if i < len(class_names) else str(i): int(np.sum(labels == i))
            for i in sorted(np.unique(labels).tolist())
        },
        "before_feature_dim": int(before_features.shape[1]),
        "before_feature_source": "raw intensities from dataset/train/data.csv",
        "raw_sample_count": int(len(raw_sample_names)),
        "after_embedding_dim": int(after_features.shape[1]),
        "tsne_params": {
            "random_state": 42,
            "before_perplexity": float(perplexity_before),
            "after_perplexity": float(perplexity_after),
            "learning_rate": "auto",
            "init": "pca",
        },
        "output_files": {
            "before_png": str(OUT_BEFORE_PNG),
            "before_svg": str(OUT_BEFORE_SVG),
            "after_png": str(OUT_AFTER_PNG),
            "after_svg": str(OUT_AFTER_SVG),
        },
    }
    with open(OUT_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"Saved: {OUT_BEFORE_PNG}")
    print(f"Saved: {OUT_BEFORE_SVG}")
    print(f"Saved: {OUT_AFTER_PNG}")
    print(f"Saved: {OUT_AFTER_SVG}")
    print(f"Saved: {OUT_STATS_JSON}")


if __name__ == "__main__":
    main()
