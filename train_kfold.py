"""
K-fold cross-validation training script
"""
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from config import Config
from train import Trainer


class KFoldTrainer:
    def __init__(self, config, n_folds=5):
        self.config = config
        self.n_folds = n_folds
        self.results = []
        
    def train_all_folds(self):
        """Train all folds"""
        print("=" * 80)
        print(f"Start{self.n_folds}-fold cross-validation training")
        print("=" * 80)
        
        all_val_accs = []
        all_val_f1s = []
        
        for fold in range(1, self.n_folds + 1):
            print(f"\n{'='*80}")
            print(f"Fold {fold}/{self.n_folds}")
            print(f"{'='*80}")
            
            # note
            fold_config = Config()
            fold_config.train_dir = f"dataset/fold_{fold}/train"
            fold_config.val_dir = f"dataset/fold_{fold}/val"
            fold_config.save_dir = f"checkpoints/fold_{fold}"
            
            # note
            Path(fold_config.save_dir).mkdir(parents=True, exist_ok=True)
            
            # note
            trainer = Trainer(fold_config)
            trainer.train()
            
            # note
            if fold == 1:
                self.class_names = trainer.class_names
                self.num_classes = trainer.num_classes
                print(f"\nAuto-detected {self.num_classes} classes: {self.class_names}")
            
            # note
            best_epoch_idx = -1
            best_val_f1 = 0.0
            for idx, epoch_record in enumerate(trainer.history['epochs']):
                if epoch_record['val']['f1_macro'] > best_val_f1:
                    best_val_f1 = epoch_record['val']['f1_macro']
                    best_epoch_idx = idx
            
            best_epoch_record = trainer.history['epochs'][best_epoch_idx]
            best_val_metrics = best_epoch_record['val']
            
            all_val_f1s.append(best_val_metrics['f1_macro'])
            all_val_accs.append(best_val_metrics['accuracy'])
            
            # note
            fold_result = {
                'fold': fold,
                'best_epoch': best_epoch_record['epoch'],
                'best_val_f1_macro': float(best_val_metrics['f1_macro']),
                'best_val_acc': float(best_val_metrics['accuracy']),
                'best_val_precision_macro': float(best_val_metrics['precision_macro']),
                'best_val_recall_macro': float(best_val_metrics['recall_macro']),
                'per_class': {}
            }
            
            # note
            for class_name, class_metrics in best_val_metrics['per_class'].items():
                fold_result['per_class'][class_name] = {
                    'precision': float(class_metrics['precision']),
                    'recall': float(class_metrics['recall']),
                    'f1': float(class_metrics['f1']),
                    'support': int(class_metrics['support'])
                }
            
            # note
            fold_result['confusion_matrix'] = best_val_metrics['confusion_matrix']
            
            self.results.append(fold_result)
            
            print(f"\nFold {fold} complete:")
            print(f"  Best Epoch: {fold_result['best_epoch']}")
            print(f"  Best Macro F1: {fold_result['best_val_f1_macro']:.4f}")
            print(f"  CorrespondingAccuracy: {fold_result['best_val_acc']:.2f}%")
            print(f"  Per-class F1:")
            for class_name, metrics in fold_result['per_class'].items():
                print(f"    {class_name}: {metrics['f1']:.4f}")
        
        # note
        mean_f1 = np.mean(all_val_f1s)
        std_f1 = np.std(all_val_f1s)
        mean_acc = np.mean(all_val_accs)
        std_acc = np.std(all_val_accs)
        
        # note
        class_metrics_summary = {}
        
        for class_name in self.class_names:
            precisions = [r['per_class'][class_name]['precision'] for r in self.results]
            recalls = [r['per_class'][class_name]['recall'] for r in self.results]
            f1s = [r['per_class'][class_name]['f1'] for r in self.results]
            
            class_metrics_summary[class_name] = {
                'mean_precision': float(np.mean(precisions)),
                'std_precision': float(np.std(precisions)),
                'mean_recall': float(np.mean(recalls)),
                'std_recall': float(np.std(recalls)),
                'mean_f1': float(np.mean(f1s)),
                'std_f1': float(np.std(f1s))
            }
        
        print("\n" + "=" * 80)
        print("K-fold cross-validation summary")
        print("=" * 80)
        print(f"\nFold Macro F1 scores:")
        for i, (f1, acc) in enumerate(zip(all_val_f1s, all_val_accs), 1):
            print(f"  Fold {i}: F1={f1:.4f}, Acc={acc:.2f}%")
        
        print(f"\nMean Macro F1: {mean_f1:.4f} ± {std_f1:.4f}")
        print(f"MeanAccuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
        
        print(f"\nPer-class mean metrics:")
        for class_name in self.class_names:
            metrics = class_metrics_summary[class_name]
            print(f"  {class_name}:")
            print(f"    Precision: {metrics['mean_precision']:.4f} ± {metrics['std_precision']:.4f}")
            print(f"    Recall: {metrics['mean_recall']:.4f} ± {metrics['std_recall']:.4f}")
            print(f"    F1: {metrics['mean_f1']:.4f} ± {metrics['std_f1']:.4f}")
        
        # note
        summary = {
            'n_folds': self.n_folds,
            'class_names': self.class_names,  # note
            'num_classes': self.num_classes,  # note
            'primary_metric': 'macro_f1',  # note
            'mean_val_f1_macro': float(mean_f1),
            'std_val_f1_macro': float(std_f1),
            'mean_val_acc': float(mean_acc),
            'std_val_acc': float(std_acc),
            'class_metrics_summary': class_metrics_summary,
            'all_folds': self.results,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        output_file = Path("checkpoints") / "kfold_results.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=4)
        
        print(f"\nResults saved to: {output_file}")
        print("=" * 80)
        
        return summary


def main():
    config = Config()
    
    # note
    if not Path("dataset/fold_1").exists():
        print("Error: K-fold dataset not found")
        print("Please run: python prepare_dataset_kfold.py first")
        return
    
    # note
    fold_info_file = Path("dataset/kfold_info.json")
    if fold_info_file.exists():
        with open(fold_info_file, 'r', encoding='utf-8') as f:
            fold_info = json.load(f)
            n_folds = fold_info['n_splits']
    else:
        n_folds = 5  # note
    
    # note
    kfold_trainer = KFoldTrainer(config, n_folds=n_folds)
    kfold_trainer.train_all_folds()


if __name__ == "__main__":
    main()
