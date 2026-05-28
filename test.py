"""
Testing script
"""
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import json
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader

from config import Config
from model import AttentionCNNClassifier
from dataset import GeneExpressionDataset


class Tester:
    def __init__(self, config, checkpoint_path, test_dir=None, output_dir=None):
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        default_test_dir = Path(getattr(config, "test_dir", "dataset/test"))
        self.test_dir = Path(test_dir) if test_dir is not None else default_test_dir

        default_output_dir = Path(getattr(config, "test_output_dir", str(self.test_dir)))
        self.output_dir = Path(output_dir) if output_dir is not None else default_output_dir

        # note
        print("Loading model weights...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # note
        if 'config' in checkpoint and checkpoint['config']:
            print("Using training configuration saved in checkpoint")
            saved_config = checkpoint['config']
            for key, value in saved_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)
        else:
            print("Warning: checkpoint has no saved config; using current config.py")

        self.config = config
        self.checkpoint = checkpoint

        # note
        normalization_params = checkpoint.get('normalization_params', {})
        norm_mean = normalization_params.get('mean', None)
        norm_std = normalization_params.get('std', None)
        batch_correction_params = checkpoint.get('batch_correction_params', None)

        use_log_transform = normalization_params.get('use_log_transform', config.use_log_transform)
        normalize_data = normalization_params.get('normalize_data', config.normalize_data)
        expected_input_dim = self._get_expected_input_dim(checkpoint, norm_mean)
        training_protein_ids = self._get_training_protein_ids(batch_correction_params)

        # note
        print("Loading test set...")
        test_dir = self.test_dir
        if not test_dir.exists():
            raise FileNotFoundError(f"Test directory not found: {test_dir}")
        resolved_test_dir = self._resolve_test_input_dir(test_dir, training_protein_ids)

        # note
        self.test_dataset = GeneExpressionDataset(
            resolved_test_dir,
            use_log=use_log_transform,
            normalize=False,
            augment=False,
            noise_std=0.0,
            norm_mean=None,
            norm_std=None
        )

        # note
        self._align_and_normalize_test_features(
            expected_input_dim=expected_input_dim,
            normalize_data=normalize_data,
            norm_mean=norm_mean,
            norm_std=norm_std,
            use_log_transform=use_log_transform,
            batch_correction_params=batch_correction_params
        )

        use_cuda = torch.cuda.is_available()
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda
        )

        # note
        if 'class_names' not in checkpoint or not checkpoint['class_names']:
            raise ValueError("checkpoint is missing class_names; strict class consistency check is unavailable.")

        self.class_names = checkpoint['class_names']
        self.num_classes = checkpoint.get('num_classes', len(self.class_names))
        print(f"Loaded class names from checkpoint: {self.class_names}")

        # note
        test_class_names = self.test_dataset.class_names
        unknown_classes = [c for c in test_class_names if c not in self.class_names]
        if unknown_classes:
            raise ValueError(
                "Test classes do not match model classes (strict mode).\n"
                f"Model class order: {self.class_names}\n"
                f"Test class order: {test_class_names}\n"
                f"Unknown classes in test set: {unknown_classes}\n"
                "Ensure labels.csv class names match training; class subsets are allowed."
            )
        if len(test_class_names) < len(self.class_names):
            print("Note: test set contains only a subset of model classes; missing classes use support=0.")

        # note
        self._remap_test_labels_to_model_indices()

        # note
        sample_data, _ = next(iter(self.test_loader))
        input_dim = sample_data.shape[1]
        print(f"Protein count: {input_dim}")

        # note
        config.input_dim = input_dim
        config.num_classes = self.num_classes

        # note
        print("Initializing model...")
        self.model = AttentionCNNClassifier(config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        best_val_acc = checkpoint.get('val_acc', None)
        best_val_f1 = checkpoint.get('val_f1_macro', None)

        if best_val_acc is not None and best_val_f1 is not None:
            print(f"Loaded model (validation set Acc: {best_val_acc:.2f}%, Macro F1: {best_val_f1:.4f})")
        elif best_val_acc is not None:
            print(f"Loaded model (validation setAccuracy: {best_val_acc:.2f}%)")
        else:
            print("Loaded model")

    def test(self):
        """Evaluate model on the test set"""
        all_preds = []
        all_labels = []
        all_probs = []

        print("\nTesting...")
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device)

                logits, _ = self.model(inputs)
                probs = torch.softmax(logits, dim=1)
                _, predicted = logits.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # note
        accuracy = 100.0 * np.sum(all_preds == all_labels) / len(all_labels)
        print(f"\nTest overall accuracy: {accuracy:.2f}%")

        # note
        print("\nClassification report:")
        report = classification_report(
            all_labels,
            all_preds,
            labels=list(range(self.num_classes)),
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        print(classification_report(
            all_labels,
            all_preds,
            labels=list(range(self.num_classes)),
            target_names=self.class_names,
            zero_division=0
        ))

        # note
        print("\n" + "=" * 50)
        print("Overall test metrics:")
        print("=" * 50)
        print(f"Accuracy (Accuracy):           {report['accuracy'] * 100:.2f}%")
        print("\nMacro average (Macro Average):")
        print(f"  Precision (Precision):        {report['macro avg']['precision'] * 100:.2f}%")
        print(f"  Recall (Recall):           {report['macro avg']['recall'] * 100:.2f}%")
        print(f"  F1-score (F1-Score):         {report['macro avg']['f1-score'] * 100:.2f}%")
        print("\nWeighted average (Weighted Average):")
        print(f"  Precision (Precision):        {report['weighted avg']['precision'] * 100:.2f}%")
        print(f"  Recall (Recall):           {report['weighted avg']['recall'] * 100:.2f}%")
        print(f"  F1-score (F1-Score):         {report['weighted avg']['f1-score'] * 100:.2f}%")
        print("=" * 50)

        # note
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(self.num_classes)))
        self.plot_confusion_matrix(cm)

        # note
        print("\nPer-class accuracy:")
        class_accuracy = {}
        for i, class_name in enumerate(self.class_names):
            row_sum = cm[i].sum()
            class_acc = 100.0 * cm[i, i] / row_sum if row_sum > 0 else 0.0
            class_accuracy[class_name] = float(class_acc)
            print(f"  {class_name}: {class_acc:.2f}%")

        # note
        auc_scores = self.plot_roc_curve(all_labels, all_probs)

        # note
        self.save_test_results(accuracy, report, class_accuracy, cm, auc_scores)

        return accuracy, all_preds, all_labels, all_probs

    def _get_expected_input_dim(self, checkpoint, norm_mean):
        """Get expected model input dimension from checkpoint"""
        ckpt_config = checkpoint.get('config', {})
        if isinstance(ckpt_config, dict) and 'input_dim' in ckpt_config:
            return int(ckpt_config['input_dim'])

        if norm_mean is not None:
            return int(len(norm_mean))

        state_dict = checkpoint.get('model_state_dict', {})
        weight_key = 'grouping.shared_projection.weight'
        if weight_key in state_dict:
            return int(state_dict[weight_key].shape[1])

        return None

    def _align_and_normalize_test_features(self, expected_input_dim, normalize_data, norm_mean, norm_std, use_log_transform, batch_correction_params):
        """Align test feature dimensions and normalize with training parameters"""
        samples = self.test_dataset.samples.astype(np.float32)
        current_dim = samples.shape[1]

        if expected_input_dim is None:
            expected_input_dim = current_dim

        if current_dim != expected_input_dim:
            print(f"Warning: Test feature dimension({current_dim})vs model input dimension({expected_input_dim})mismatch")
            print("  Align dimensions in order by zero-padding or truncation")
            aligned_samples = np.zeros((samples.shape[0], expected_input_dim), dtype=np.float32)
            copy_dim = min(current_dim, expected_input_dim)
            aligned_samples[:, :copy_dim] = samples[:, :copy_dim]
            samples = aligned_samples

        # note
        samples = self._apply_test_batch_correction(
            samples=samples,
            batch_correction_params=batch_correction_params,
            use_log_transform=use_log_transform
        )

        # note
        norm_mean_arr = np.array(norm_mean, dtype=np.float32) if norm_mean is not None else None
        norm_std_arr = np.array(norm_std, dtype=np.float32) if norm_std is not None else None

        if (
            norm_mean_arr is not None and
            norm_std_arr is not None and
            len(norm_mean_arr) == expected_input_dim and
            len(norm_std_arr) == expected_input_dim
        ):
            norm_std_arr[norm_std_arr == 0] = 1.0
            samples = (samples - norm_mean_arr) / norm_std_arr
            self.test_dataset.norm_mean = norm_mean_arr
            self.test_dataset.norm_std = norm_std_arr
            print("  Using external normalization parameters from the training set")
        elif normalize_data:
            print("Warning: training normalization parameters not found; falling back to test-set normalization")
            local_mean = samples.mean(axis=0).astype(np.float32)
            local_std = samples.std(axis=0).astype(np.float32)
            local_std[local_std == 0] = 1.0
            samples = (samples - local_mean) / local_std
            self.test_dataset.norm_mean = local_mean
            self.test_dataset.norm_std = local_std
        else:
            self.test_dataset.norm_mean = None
            self.test_dataset.norm_std = None

        self.test_dataset.samples = samples

    def _apply_test_batch_correction(self, samples, batch_correction_params, use_log_transform):
        """Map test samples to the training reference batch space with single-sample anchor median shift"""
        if not batch_correction_params or not batch_correction_params.get('enabled', False):
            print("  Batch mapping parameters not found; skipping batch correction")
            return samples

        if not use_log_transform:
            print("Warning: not in log space; skipping batch correction. Use consistent log transforms for training and testing.")
            return samples

        ref_median = np.array(batch_correction_params.get('ref_median', []), dtype=np.float32)
        anchor_indices = np.array(batch_correction_params.get('anchor_indices', []), dtype=np.int64)
        min_anchor_count = int(batch_correction_params.get('min_anchor_count', 20))

        if len(ref_median) == 0 or len(anchor_indices) == 0:
            print("  Batch mapping parameters are incomplete; skipping batch correction")
            return samples

        dim = samples.shape[1]
        valid_anchor_idx = anchor_indices[(anchor_indices >= 0) & (anchor_indices < dim)]
        if len(valid_anchor_idx) == 0:
            print("  No valid anchor protein indices; skipping correction")
            return samples

        if len(ref_median) != dim:
            # note
            ref_aligned = np.zeros(dim, dtype=np.float32)
            copy_dim = min(dim, len(ref_median))
            ref_aligned[:copy_dim] = ref_median[:copy_dim]
            ref_median = ref_aligned

        corrected = samples.copy()
        valid_sample_count = 0
        deltas = []

        for i in range(samples.shape[0]):
            anchor_vals = samples[i, valid_anchor_idx]
            anchor_ref = ref_median[valid_anchor_idx]

            # note
            valid_mask = (anchor_vals > 0) & np.isfinite(anchor_vals) & np.isfinite(anchor_ref)
            valid_n = int(valid_mask.sum())
            if valid_n < min_anchor_count:
                continue

            delta = float(np.median(anchor_vals[valid_mask] - anchor_ref[valid_mask]))
            deltas.append(delta)

            # note
            nonzero_mask = samples[i] > 0
            corrected[i, nonzero_mask] = samples[i, nonzero_mask] - delta
            valid_sample_count += 1

        if valid_sample_count > 0:
            print(
                f"  Applied test batch correction: {valid_sample_count}/{samples.shape[0]} samples, "
                f"deltamedian={np.median(deltas):.4f}"
            )
        else:
            print(
                "Warning: insufficient valid anchor proteins; batch correction skipped."
                f"(requires at least {min_anchor_count} valid anchor proteins)"
            )

        return corrected

    def _get_training_protein_ids(self, batch_correction_params):
        """Read training protein order from checkpoint for test-set reordering"""
        if not batch_correction_params:
            return None
        protein_ids = batch_correction_params.get('protein_ids', None)
        if not protein_ids:
            return None
        return [str(x) for x in protein_ids]

    def _remap_test_labels_to_model_indices(self):
        """Map test-set label indices to model class indices"""
        test_class_names = self.test_dataset.class_names
        model_class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        test_to_model = {i: model_class_to_idx[name] for i, name in enumerate(test_class_names)}

        remapped_labels = np.array([test_to_model[int(y)] for y in self.test_dataset.labels], dtype=np.int64)
        self.test_dataset.labels = remapped_labels

    def _resolve_test_input_dir(self, test_dir, training_protein_ids=None):
        """Find data/labels CSV or XLSX files under the test directory and normalize to CSV input"""
        data_file = self._find_input_file(test_dir, "data")
        labels_file = self._find_input_file(test_dir, "labels")

        print(f"  data file: {data_file}")
        print(f"  labels file: {labels_file}")

        resolved_dir = test_dir / "_resolved_input"
        resolved_dir.mkdir(exist_ok=True)

        data_df = self._read_table(data_file, index_col=0)
        labels_df = self._read_table(labels_file, index_col=None)

        # note
        if training_protein_ids is not None and len(training_protein_ids) > 0:
            original_n = data_df.shape[0]
            data_df.index = data_df.index.astype(str)
            data_df = data_df.reindex(training_protein_ids, fill_value=0.0)
            print(
                f"  Aligned to training protein order: {original_n} -> {data_df.shape[0]} rows "
                f"(training protein count={len(training_protein_ids)})"
            )

        data_out = resolved_dir / "data.csv"
        labels_out = resolved_dir / "labels.csv"
        data_df.to_csv(data_out, encoding="utf-8")
        labels_df.to_csv(labels_out, index=False, encoding="utf-8")

        return resolved_dir

    def _find_input_file(self, root_dir, stem_name):
        """Find CSV or XLSX files by data/labels stem name"""
        allowed_suffixes = {".csv", ".xlsx"}

        # note
        for suffix in [".csv", ".xlsx"]:
            p = root_dir / f"{stem_name}{suffix}"
            if p.exists():
                return p

        # note
        candidates = []
        for p in root_dir.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in allowed_suffixes:
                continue
            if p.stem.lower() == stem_name.lower():
                candidates.append(p)

        if len(candidates) == 0:
            raise FileNotFoundError(
                f"Could not find {stem_name}.csv or {stem_name}.xlsx"
            )
        if len(candidates) > 1:
            candidate_str = "\n".join([str(c) for c in candidates[:10]])
            raise ValueError(
                f"In {root_dir} foundmultiple {stem_name} files found; keep only one.\n{candidate_str}"
            )

        return candidates[0]

    def _read_table(self, path, index_col=None):
        """Read CSV or XLSX file"""
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, index_col=index_col)
        if suffix == ".xlsx":
            return pd.read_excel(path, index_col=index_col)
        raise ValueError(f"Unsupported file format: {path}")

    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix in publication style"""
        # note
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12

        fig, ax = plt.subplots(figsize=(6, 5))

        # note
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'},
            ax=ax,
            linewidths=0.5,
            linecolor='gray'
        )

        # note
        ax.set_ylabel('True Label', fontweight='bold', fontsize=14)
        ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=14)

        # note
        ax.set_xticklabels(self.class_names, rotation=0)
        ax.set_yticklabels(self.class_names, rotation=0)

        # note
        plt.tight_layout()

        self.output_dir.mkdir(exist_ok=True)
        save_path = self.output_dir / 'confusion_matrix.png'
        save_path_svg = self.output_dir / 'confusion_matrix.svg'

        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(save_path_svg, format='svg', bbox_inches='tight', facecolor='white')

        print("\nConfusion matrix saved to:")
        print(f"  PNG: {save_path}")
        print(f"  SVG: {save_path_svg}")

        plt.close()

    def plot_roc_curve(self, all_labels, all_probs):
        """Plot ROC curve with multiclass support"""
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # note
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.linewidth'] = 1.5
        # note
        plt.rcParams['path.simplify'] = False

        # note
        fig, ax = plt.subplots(figsize=(7, 6))

        # note
        if self.num_classes == 2:
            # note
            if len(np.unique(all_labels)) < 2:
                auc_scores = {'overall': None}
            else:
                fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1], drop_intermediate=False)
                roc_auc = auc(fpr, tpr)

                # note
                ax.step(
                    fpr,
                    tpr,
                    where='post',
                    color='#3498DB',
                    linewidth=2.5,
                    label=f'ROC Curve (AUC = {roc_auc:.3f})',
                )
                auc_scores = {'overall': float(roc_auc)}
        else:
            # note
            colors = plt.cm.Set2(np.linspace(0, 1, self.num_classes))
            auc_scores = {}

            # note
            y_bin = label_binarize(all_labels, classes=range(self.num_classes))
            valid_auc_values = []

            for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
                if len(np.unique(y_bin[:, i])) < 2:
                    auc_scores[class_name] = None
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i], drop_intermediate=False)
                roc_auc = auc(fpr, tpr)
                auc_scores[class_name] = float(roc_auc)
                valid_auc_values.append(roc_auc)
                
                ax.step(
                    fpr,
                    tpr,
                    where='post',
                    color=color,
                    linewidth=2.5,
                    label=f'{class_name} (AUC = {roc_auc:.3f})',
                )

            # note
            auc_scores['macro_avg'] = float(np.mean(valid_auc_values)) if valid_auc_values else None

        # note
        ax.plot([0, 1], [0, 1], 
               color='gray', 
               linestyle='--', 
               linewidth=1.5,
               alpha=0.5,
               label='Random Classifier')

        # note
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=14)
        ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=14)

        # note
        ax.tick_params(axis='both', which='major', labelsize=12, width=1.5, length=6)
        ax.set_xticks(np.arange(0, 1.1, 0.2))
        ax.set_yticks(np.arange(0, 1.1, 0.2))

        # note
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

        # note
        ax.legend(loc='lower right', 
                 frameon=True, 
                 fancybox=False,
                 edgecolor='black',
                 fontsize=11,
                 framealpha=0.95)

        # note
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        # note
        plt.tight_layout()

        self.output_dir.mkdir(exist_ok=True)
        png_path = self.output_dir / 'roc_curve.png'
        svg_path = self.output_dir / 'roc_curve.svg'

        # note
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')

        print("\nROC curve saved to:")
        print(f"  PNG: {png_path}")
        print(f"  SVG: {svg_path}")

        if self.num_classes == 2:
            if auc_scores['overall'] is None:
                print("\nAUC score: N/A (test set contains only one class)")
            else:
                print(f"\nAUC score: {auc_scores['overall']:.4f}")
        else:
            print(f"\nPer-class AUC score:")
            for class_name in self.class_names:
                class_auc = auc_scores[class_name]
                if class_auc is None:
                    print(f"  {class_name}: N/A")
                else:
                    print(f"  {class_name}: {class_auc:.4f}")
            if auc_scores['macro_avg'] is None:
                print("  Macro average: N/A")
            else:
                print(f"  Macro average: {auc_scores['macro_avg']:.4f}")

        plt.close()

        # note
        auc_file = self.output_dir / 'auc_scores.json'
        with open(auc_file, 'w', encoding='utf-8') as f:
            json.dump(auc_scores, f, indent=4, ensure_ascii=False)
        print(f"AUC scores saved to: {auc_file}")

        return auc_scores

    def save_test_results(self, accuracy, report, class_accuracy, cm, auc_scores):
        """Save test results to JSON"""
        self.output_dir.mkdir(exist_ok=True)

        results = {
            'test_accuracy': float(accuracy),
            'macro_avg': {
                'precision': float(report['macro avg']['precision']),
                'recall': float(report['macro avg']['recall']),
                'f1_score': float(report['macro avg']['f1-score'])
            },
            'weighted_avg': {
                'precision': float(report['weighted avg']['precision']),
                'recall': float(report['weighted avg']['recall']),
                'f1_score': float(report['weighted avg']['f1-score'])
            },
            'per_class_accuracy': class_accuracy,
            'auc_scores': auc_scores,
            'confusion_matrix': cm.tolist(),
            'class_names': self.class_names
        }

        save_path = self.output_dir / 'test_results.json'
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        print(f"\nTest results saved to: {save_path}")


def main():
    config = Config()
    checkpoint_path = Path(config.save_dir) / 'best_model.pth'

    if not checkpoint_path.exists():
        print(f"Error: Model file not found {checkpoint_path}")
        return

    tester = Tester(config, checkpoint_path)
    tester.test()


if __name__ == "__main__":
    main()
