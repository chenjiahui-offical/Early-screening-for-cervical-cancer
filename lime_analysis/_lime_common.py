#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
import torch
from lime.lime_tabular import LimeTabularExplainer


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config  # noqa: E402
from dataset import GeneExpressionDataset  # noqa: E402
from model import AttentionCNNClassifier  # noqa: E402


def load_plot_style() -> tuple[dict, dict, dict]:
    style_path = ROOT_DIR / "bioinformatics" / "plot_style_config.py"
    default_global = {"font_family": "Times New Roman", "base_font_size": 12, "axes_linewidth": 1.5}
    default_academic = {
        "title_font_size": 14,
        "title_font_weight": "bold",
        "axis_title_font_size": 12,
        "axis_title_font_weight": "bold",
        "tick_label_font_size": 10,
        "tick_label_font_weight": "bold",
        "axis_and_tick_linewidth": 1.5,
        "tick_length": 6,
        "grid_linewidth": 1.0,
        "grid_alpha": 0.30,
        "grid_linestyle": "--",
        "figure_width": 5,
        "figure_height": 4,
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


def _load_sample_names(label_csv: Path) -> List[str]:
    df = pd.read_csv(label_csv)
    return df["Sample"].astype(str).tolist()


def _get_feature_names(train_data_csv: Path) -> List[str]:
    # note
    df = pd.read_csv(train_data_csv, usecols=[0], encoding="utf-8-sig")
    first_col = df.columns[0]
    return df[first_col].astype(str).str.strip().tolist()


def build_model_bundle() -> Dict[str, object]:
    cfg = Config()
    ckpt_path = ROOT_DIR / "checkpoints" / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm_params = ckpt.get("normalization_params", None)

    use_log = norm_params["use_log_transform"] if norm_params else cfg.use_log_transform
    normalize = norm_params["normalize_data"] if norm_params else cfg.normalize_data
    norm_mean = norm_params["mean"] if norm_params else None
    norm_std = norm_params["std"] if norm_params else None

    train_ds = GeneExpressionDataset(
        cfg.train_dir,
        use_log=use_log,
        normalize=normalize,
        augment=False,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    val_ds = GeneExpressionDataset(
        cfg.val_dir,
        use_log=use_log,
        normalize=normalize,
        augment=False,
        norm_mean=train_ds.norm_mean,
        norm_std=train_ds.norm_std,
    )
    test_ds = GeneExpressionDataset(
        "dataset/test",
        use_log=use_log,
        normalize=normalize,
        augment=False,
        norm_mean=train_ds.norm_mean,
        norm_std=train_ds.norm_std,
    )

    class_names = ckpt.get("class_names", train_ds.class_names)
    cfg.input_dim = train_ds.samples.shape[1]
    cfg.num_classes = len(class_names)

    model = AttentionCNNClassifier(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sample_names = (
        _load_sample_names(ROOT_DIR / "dataset" / "train" / "labels.csv")
        + _load_sample_names(ROOT_DIR / "dataset" / "val" / "labels.csv")
        + _load_sample_names(ROOT_DIR / "dataset" / "test" / "labels.csv")
    )

    x_train = train_ds.samples.copy()
    y_train = train_ds.labels.copy()
    x_all = np.concatenate([train_ds.samples, val_ds.samples, test_ds.samples], axis=0)
    y_all = np.concatenate([train_ds.labels, val_ds.labels, test_ds.labels], axis=0)

    feature_names = _get_feature_names(ROOT_DIR / cfg.train_dir / "data.csv")
    if len(feature_names) != x_all.shape[1]:
        raise ValueError("Feature-name count does not match input dimension; check dataset/train/data.csv")

    def predict_proba_fn(x_np: np.ndarray, batch_size: int = 256) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(x_np), batch_size):
                x_batch = torch.tensor(x_np[i : i + batch_size], dtype=torch.float32)
                logits, _ = model(x_batch)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                out.append(probs)
        return np.vstack(out)

    probs_all = predict_proba_fn(x_all)
    pred_all = np.argmax(probs_all, axis=1)

    return {
        "model": model,
        "class_names": class_names,
        "feature_names": feature_names,
        "sample_names": sample_names,
        "x_train": x_train,
        "y_train": y_train,
        "x_all": x_all,
        "y_all": y_all,
        "pred_all": pred_all,
        "probs_all": probs_all,
        "predict_proba_fn": predict_proba_fn,
    }


def build_lime_explainer(
    x_train: np.ndarray,
    feature_names: List[str],
    class_names: List[str],
    random_state: int = 42,
) -> LimeTabularExplainer:
    return LimeTabularExplainer(
        training_data=x_train,
        mode="classification",
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=False,
        random_state=random_state,
    )


def lime_top_features_for_label(
    exp,
    target_label: int,
    feature_names: List[str],
) -> pd.DataFrame:
    weights = exp.as_map()[target_label]
    rows = []
    for fid, w in weights:
        rows.append({"feature_id": int(fid), "feature": feature_names[int(fid)], "weight": float(w)})
    df = pd.DataFrame(rows)
    df["abs_weight"] = df["weight"].abs()
    return df.sort_values("abs_weight", ascending=False).reset_index(drop=True)
