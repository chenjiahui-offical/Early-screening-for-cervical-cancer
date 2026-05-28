"""
Evaluation script
"""
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import json
import matplotlib.pyplot as plt
import seaborn as sns

from config import Config
from model import AttentionCNNClassifier
from dataset import get_dataloaders


class Evaluator:
    def __init__(self, config, checkpoint_path):
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        # note
        print("Loading model weights...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # note
        if 'config' in checkpoint and checkpoint['config']:
            print("Using training configuration saved in checkpoint")
            saved_config = checkpoint['config']
            # note
            for key, value in saved_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)
        else:
            print("Warning: checkpoint has no saved config; using current config.py")
        
        self.config = config
        
        # note
        print("Loading data...")
        _, self.val_loader, normalization_params = get_dataloaders(config)
        
        # note
        if 'class_names' in checkpoint:
            self.class_names = checkpoint['class_names']
            self.num_classes = checkpoint.get('num_classes', len(self.class_names))
            print(f"Loaded class names from checkpoint: {self.class_names}")
        else:
            self.class_names = normalization_params['class_names']
            self.num_classes = normalization_params['num_classes']
            print(f"Auto-detected classes from dataset: {self.class_names}")
        
        # note
        sample_data, _ = next(iter(self.val_loader))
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
        
        print(f"Loaded model (validation accuracy: {checkpoint['val_acc']:.2f}%)")
        
    def evaluate(self):
        """Evaluate model"""
        all_preds = []
        all_labels = []
        all_probs = []
        
        print("\nEvaluating...")
        with torch.no_grad():
            for inputs, labels in self.val_loader:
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
        accuracy = 100. * np.sum(all_preds == all_labels) / len(all_labels)
        print(f"\nOverall accuracy: {accuracy:.2f}%")
        
        # note
        print("\nClassification report:")
        report = classification_report(all_labels, all_preds, target_names=self.class_names, output_dict=True)
        print(classification_report(all_labels, all_preds, target_names=self.class_names))
        
        # note
        print("\n" + "="*50)
        print("Overall metrics:")
        print("="*50)
        print(f"Accuracy (Accuracy):           {report['accuracy']*100:.2f}%")
        print(f"\nMacro average (Macro Average):")
        print(f"  Precision (Precision):        {report['macro avg']['precision']*100:.2f}%")
        print(f"  Recall (Recall):           {report['macro avg']['recall']*100:.2f}%")
        print(f"  F1-score (F1-Score):         {report['macro avg']['f1-score']*100:.2f}%")
        print(f"\nWeighted average (Weighted Average):")
        print(f"  Precision (Precision):        {report['weighted avg']['precision']*100:.2f}%")
        print(f"  Recall (Recall):           {report['weighted avg']['recall']*100:.2f}%")
        print(f"  F1-score (F1-Score):         {report['weighted avg']['f1-score']*100:.2f}%")
        print("="*50)
        
        # note
        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm)
        
        # note
        print("\nPer-class accuracy:")
        for i, class_name in enumerate(self.class_names):
            class_acc = 100. * cm[i, i] / cm[i].sum()
            print(f"  {class_name}: {class_acc:.2f}%")
        
        # note
        self.plot_roc_curve(all_labels, all_probs)
        
        return accuracy, all_preds, all_labels, all_probs
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix in publication style"""
        # note
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        
        fig, ax = plt.subplots(figsize=(6, 5))
        
        # note
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'},
                    ax=ax,
                    linewidths=0.5,
                    linecolor='gray')
        
        # note
        ax.set_ylabel('True Label', fontweight='bold', fontsize=14)
        ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=14)
        
        # note
        ax.set_xticklabels(self.class_names, rotation=0)
        ax.set_yticklabels(self.class_names, rotation=0)
        
        # note
        plt.tight_layout()
        
        # note
        save_path = Path(self.config.save_dir) / 'confusion_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        # note
        save_path_svg = Path(self.config.save_dir) / 'confusion_matrix.svg'
        plt.savefig(save_path_svg, format='svg', bbox_inches='tight', facecolor='white')
        
        print(f"\nConfusion matrix saved to:")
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
            
            for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
                fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i], drop_intermediate=False)
                roc_auc = auc(fpr, tpr)
                auc_scores[class_name] = float(roc_auc)
                
                ax.step(
                    fpr,
                    tpr,
                    where='post',
                    color=color,
                    linewidth=2.5,
                    label=f'{class_name} (AUC = {roc_auc:.3f})',
                )
            
            # note
            macro_auc = np.mean(list(auc_scores.values()))
            auc_scores['macro_avg'] = float(macro_auc)
        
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
        
        # note
        png_path = Path(self.config.save_dir) / 'roc_curve.png'
        svg_path = Path(self.config.save_dir) / 'roc_curve.svg'
        plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')
        
        print(f"\nROC curve saved to:")
        print(f"  PNG: {png_path}")
        print(f"  SVG: {svg_path}")
        
        if self.num_classes == 2:
            print(f"\nAUC score: {auc_scores['overall']:.4f}")
        else:
            print(f"\nPer-class AUC score:")
            for class_name in self.class_names:
                print(f"  {class_name}: {auc_scores[class_name]:.4f}")
            print(f"  Macro average: {auc_scores['macro_avg']:.4f}")
        
        plt.close()
        
        # note
        auc_file = Path(self.config.save_dir) / 'auc_scores.json'
        with open(auc_file, 'w') as f:
            json.dump(auc_scores, f, indent=4)
        print(f"AUC scores saved to: {auc_file}")


def main():
    config = Config()
    checkpoint_path = Path(config.save_dir) / 'best_model.pth'
    
    if not checkpoint_path.exists():
        print(f"Error: Model file not found {checkpoint_path}")
        return
    
    evaluator = Evaluator(config, checkpoint_path)
    evaluator.evaluate()


if __name__ == "__main__":
    main()
