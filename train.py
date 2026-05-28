"""
Training script
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from config import Config
from model import AttentionCNNClassifier, count_parameters
from dataset import get_dataloaders
from focal_loss import FocalLoss


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        # note
        self._set_seed(config.seed)
        
        # note
        self.save_dir = Path(config.save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # note
        print("Loading data...")
        self.train_loader, self.val_loader, self.normalization_params = get_dataloaders(config)
        
        # note
        self.class_names = self.normalization_params['class_names']
        self.num_classes = self.normalization_params['num_classes']
        print(f"\nAuto-detected {self.num_classes} classes: {self.class_names}")

        # note
        self.batch_correction_params = self._build_batch_correction_params()
        
        # note
        sample_data, _ = next(iter(self.train_loader))
        self.input_dim = sample_data.shape[1]
        print(f"Protein count: {self.input_dim}")
        
        # note
        config.input_dim = self.input_dim
        config.num_classes = self.num_classes
        
        # note
        if self.normalization_params['mean'] is not None:
            print(f"\nNormalization parameters:")
            print(f"  Mean range: [{self.normalization_params['mean'].min():.4f}, {self.normalization_params['mean'].max():.4f}]")
            print(f"  Std range: [{self.normalization_params['std'].min():.4f}, {self.normalization_params['std'].max():.4f}]")
        
        # note
        print("\nCreating model...")
        self.model = AttentionCNNClassifier(config).to(self.device)
        print(f"Model parameters: {count_parameters(self.model):,}")
        
        # note
        class_weights = None
        if config.use_class_weights:
            train_labels = np.array([label for _, label in self.train_loader.dataset])
            class_counts = np.bincount(train_labels)
            class_weights = 1.0 / class_counts
            class_weights = class_weights / class_weights.sum() * len(class_counts)  # note
            class_weights = torch.FloatTensor(class_weights).to(self.device)
            
            # note
            print(f"\nClass weights:")
            for i, class_name in enumerate(self.class_names):
                print(f"  {class_name}: {class_weights[i]:.3f}")
        else:
            print("\nNot using class weights")
        
        # note
        if config.use_focal_loss:
            print(f"Using Focal Loss (gamma={config.focal_gamma})")
            self.criterion = FocalLoss(alpha=class_weights, gamma=config.focal_gamma)
        else:
            if class_weights is not None:
                print("Using weighted cross-entropy loss")
                self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            else:
                print("Using standard cross-entropy loss")
                self.criterion = nn.CrossEntropyLoss()
            
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # note
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=config.scheduler_factor,
            patience=config.scheduler_patience
        )
        
        # note
        self.history = {
            'epochs': [],
            'metadata': {
                'model_params': count_parameters(self.model),
                'train_samples': len(self.train_loader.dataset),
                'val_samples': len(self.val_loader.dataset),
                'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        }
        
        # note
        self.best_val_f1 = 0.0
        self.best_val_acc = 0.0  # note
        self.patience_counter = 0
        
    def _set_seed(self, seed):
        """Set random seed"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _build_batch_correction_params(self):
        """Build test-time batch mapping parameters in log space"""
        train_data_path = Path(self.config.train_dir) / "data.csv"
        if not train_data_path.exists():
            print(f"Warning: Training data not found; skipping batch mapping parameter construction: {train_data_path}")
            return None

        train_df = pd.read_csv(train_data_path, index_col=0)
        protein_ids = train_df.index.astype(str).tolist()
        raw = train_df.values.astype(np.float32)

        if self.config.use_log_transform:
            log_data = np.log10(raw + 1.0)
        else:
            # note
            log_data = raw.copy()

        ref_median = np.zeros(log_data.shape[0], dtype=np.float32)
        valid_counts = np.zeros(log_data.shape[0], dtype=np.int32)

        # note
        for i in range(log_data.shape[0]):
            mask = raw[i] > 0
            valid_counts[i] = int(mask.sum())
            if valid_counts[i] > 0:
                ref_median[i] = float(np.median(log_data[i, mask]))
            else:
                ref_median[i] = 0.0

        min_valid_count = max(3, int(np.ceil(raw.shape[1] * 0.5)))
        anchor_indices = np.where(valid_counts >= min_valid_count)[0].astype(np.int32)

        params = {
            'enabled': True,
            'method': 'anchor_median_shift',
            'protein_ids': protein_ids,
            'ref_median': ref_median.tolist(),
            'anchor_indices': anchor_indices.tolist(),
            'min_anchor_count': max(20, int(min(200, len(anchor_indices) * 0.1))),
            'use_log_transform': bool(self.config.use_log_transform)
        }

        print("\nBatch mapping parameters:")
        print(f"  training protein count: {len(protein_ids)}")
        print(f"  Anchor protein count: {len(anchor_indices)}")
        print(f"  Minimum valid anchors: {params['min_anchor_count']}")
        return params
    

        
    def train_epoch(self):
        """Train one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # note
            self.optimizer.zero_grad()
            logits, _ = self.model(inputs)
            loss = self.criterion(logits, labels)
            
            # note
            loss.backward()
            self.optimizer.step()
            
            # note
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # note
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        # note
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = self._compute_metrics(all_preds, all_labels)
        metrics['loss'] = avg_loss
        metrics['accuracy'] = accuracy
        
        return metrics
    
    def validate(self):
        """Validation"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc="Validation"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                logits, _ = self.model(inputs)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        # note
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = self._compute_metrics(all_preds, all_labels)
        metrics['loss'] = avg_loss
        metrics['accuracy'] = accuracy
        
        return metrics
    
    def _compute_metrics(self, preds, labels):
        """Compute detailed metrics"""
        # note
        precision_macro = precision_score(labels, preds, average='macro', zero_division=0)
        recall_macro = recall_score(labels, preds, average='macro', zero_division=0)
        f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
        
        # note
        precision_per_class = precision_score(labels, preds, average=None, zero_division=0)
        recall_per_class = recall_score(labels, preds, average=None, zero_division=0)
        f1_per_class = f1_score(labels, preds, average=None, zero_division=0)
        
        # note
        cm = confusion_matrix(labels, preds)
        
        metrics = {
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'per_class': {}
        }
        
        for i, class_name in enumerate(self.class_names):
            metrics['per_class'][class_name] = {
                'precision': float(precision_per_class[i]) if i < len(precision_per_class) else 0.0,
                'recall': float(recall_per_class[i]) if i < len(recall_per_class) else 0.0,
                'f1': float(f1_per_class[i]) if i < len(f1_per_class) else 0.0,
                'support': int(np.sum(labels == i))
            }
        
        # note
        metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def train(self):
        """Full training loop"""
        print(f"\nStart training (device: {self.device})")
        print("=" * 60)
        
        for epoch in range(1, self.config.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.config.num_epochs}")
            
            # note
            train_metrics = self.train_epoch()
            
            # note
            val_metrics = self.validate()
            
            # note
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # note
            self.scheduler.step(val_metrics['f1_macro'])
            
            # note
            epoch_record = {
                'epoch': epoch,
                'learning_rate': current_lr,
                'train': train_metrics,
                'val': val_metrics,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            self.history['epochs'].append(epoch_record)
            
            # note
            print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%, "
                  f"F1: {train_metrics['f1_macro']:.4f}")
            print(f"Validation - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%, "
                  f"F1: {val_metrics['f1_macro']:.4f}")
            print(f"Learning rate: {current_lr:.6f}")
            
            # note
            print("\nPer-class validation F1 scores:")
            for class_name, metrics in val_metrics['per_class'].items():
                print(f"  {class_name}: {metrics['f1']:.4f} (support: {metrics['support']})")
            
            # note
            if val_metrics['f1_macro'] > self.best_val_f1 + self.config.min_delta:
                self.best_val_f1 = val_metrics['f1_macro']
                self.best_val_acc = val_metrics['accuracy']  # note
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                print(f"\n✓ Saved best model (Macro F1: {val_metrics['f1_macro']:.4f}, Acc: {val_metrics['accuracy']:.2f}%)")
            else:
                self.patience_counter += 1
                print(f"Early stopping counter: {self.patience_counter}/{self.config.patience}")
                
            # note
            if self.patience_counter >= self.config.patience:
                print(f"\nEarly stopping triggered (patience={self.config.patience})")
                break
        
        # note
        self.history['metadata']['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.history['metadata']['best_val_f1'] = self.best_val_f1
        self.history['metadata']['best_val_acc'] = self.best_val_acc
        self.history['metadata']['total_epochs'] = len(self.history['epochs'])
        
        # note
        self.save_history()
        
        # note
        self.plot_training_curves()
        
        print("\n" + "=" * 60)
        print(f"Training complete. Best Macro F1: {self.best_val_f1:.4f}, Accuracy: {self.best_val_acc:.2f}%")
        
    def save_checkpoint(self, epoch, val_metrics, is_best=False):
        """Save checkpoint"""
        # note
        config_dict = {key: getattr(self.config, key) for key in dir(self.config) 
                      if not key.startswith('_') and not callable(getattr(self.config, key))}
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_f1_macro': val_metrics['f1_macro'] if isinstance(val_metrics, dict) else val_metrics,
            'val_acc': val_metrics['accuracy'] if isinstance(val_metrics, dict) else val_metrics,
            'val_metrics': val_metrics if isinstance(val_metrics, dict) else None,
            'config': config_dict,
            'normalization_params': self.normalization_params,  # note
            'batch_correction_params': self.batch_correction_params,  # note
            'class_names': self.class_names,  # note
            'num_classes': self.num_classes  # note
        }
        
        if is_best:
            path = self.save_dir / 'best_model.pth'
        else:
            path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'
            
        torch.save(checkpoint, path)
    
    def save_history(self):
        """Save training history"""
        history_path = self.save_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"Training history saved to: {history_path}")
    
    def plot_training_curves(self):
        """Plot training curves"""
        # note
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.linewidth'] = 1.5
        
        epochs = [record['epoch'] for record in self.history['epochs']]
        train_loss = [record['train']['loss'] for record in self.history['epochs']]
        val_loss = [record['val']['loss'] for record in self.history['epochs']]
        train_acc = [record['train']['accuracy'] for record in self.history['epochs']]
        val_acc = [record['val']['accuracy'] for record in self.history['epochs']]
        train_f1 = [record['train']['f1_macro'] for record in self.history['epochs']]
        val_f1 = [record['val']['f1_macro'] for record in self.history['epochs']]
        learning_rates = [record['learning_rate'] for record in self.history['epochs']]

        def _style_axis(ax, xlabel, ylabel):
            ax.set_xlabel(xlabel, fontweight='bold', fontsize=14)
            ax.set_ylabel(ylabel, fontweight='bold', fontsize=14)
            ax.tick_params(axis='both', which='major', labelsize=12, width=1.5, length=6)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)

        def _style_legend(ax, loc='best'):
            ax.legend(
                loc=loc,
                frameon=True,
                fancybox=False,
                edgecolor='black',
                fontsize=11,
                framealpha=0.95
            )
        
        # note
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(epochs, train_loss, label='Train Loss', marker='o', markersize=4, linewidth=2.2)
        ax.plot(epochs, val_loss, label='Val Loss', marker='s', markersize=4, linewidth=2.2)
        _style_axis(ax, 'Epoch', 'Loss')
        _style_legend(ax)
        plt.tight_layout()
        plt.savefig(self.save_dir / 'loss_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(self.save_dir / 'loss_curve.svg', format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        # note
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(epochs, train_acc, label='Train Accuracy', marker='o', markersize=4, linewidth=2.2)
        ax.plot(epochs, val_acc, label='Val Accuracy', marker='s', markersize=4, linewidth=2.2)
        _style_axis(ax, 'Epoch', 'Accuracy (%)')
        _style_legend(ax)
        plt.tight_layout()
        plt.savefig(self.save_dir / 'accuracy_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(self.save_dir / 'accuracy_curve.svg', format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        # note
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(epochs, train_f1, label='Train F1 (Macro)', marker='o', markersize=4, linewidth=2.2)
        ax.plot(epochs, val_f1, label='Val F1 (Macro)', marker='s', markersize=4, linewidth=2.2)
        _style_axis(ax, 'Epoch', 'F1 Score')
        _style_legend(ax)
        plt.tight_layout()
        plt.savefig(self.save_dir / 'f1_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(self.save_dir / 'f1_curve.svg', format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        # note
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(epochs, learning_rates, marker='o', markersize=4, linewidth=2.2, color='green', label='Learning Rate')
        ax.set_yscale('log')
        _style_axis(ax, 'Epoch', 'Learning Rate')
        _style_legend(ax, loc='upper right')
        plt.tight_layout()
        plt.savefig(self.save_dir / 'learning_rate_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(self.save_dir / 'learning_rate_curve.svg', format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Training curves saved to: {self.save_dir}")


def main():
    config = Config()
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
