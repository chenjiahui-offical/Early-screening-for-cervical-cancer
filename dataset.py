"""
Dataset loader with automatic class detection
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class GeneExpressionDataset(Dataset):
    """Protein expression dataset with automatic class detection"""
    
    def __init__(self, data_dir, use_log=True, normalize=True, augment=False, noise_std=0.01, norm_mean=None, norm_std=None):
        """
        Args:
            data_dir: Data directory containing data.csv and labels.csv
            use_log: Whether to apply log transformation
            normalize: Whether to normalize data
            augment: Whether to use data augmentation
            noise_std: Noise standard deviation for data augmentation
            norm_mean: External normalization mean for validation/test sets
            norm_std: External normalization std for validation/test sets
        """
        self.data_dir = Path(data_dir)
        self.use_log = use_log
        self.normalize = normalize
        self.augment = augment
        self.noise_std = noise_std
        self.samples = []
        self.labels = []
        self.class_names = []
        self.label_to_idx = {}
        
        # note
        self.external_norm_mean = norm_mean
        self.external_norm_std = norm_std
        
        # note
        self._load_data()
        
    def _load_data(self):
        """Load data from data.csv and labels.csv"""
        data_file = self.data_dir / "data.csv"
        labels_file = self.data_dir / "labels.csv"
        
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        if not labels_file.exists():
            raise FileNotFoundError(f"Label file not found: {labels_file}")
        
        # note
        df_data = pd.read_csv(data_file, index_col=0)
        
        # note
        df_labels = pd.read_csv(labels_file)
        
        # note
        self.class_names = sorted(df_labels['Label'].unique().tolist())
        self.label_to_idx = {label: idx for idx, label in enumerate(self.class_names)}
        
        print(f"Auto-detected {len(self.class_names)} classes: {self.class_names}")
        
        # note
        for _, row in df_labels.iterrows():
            sample_name = row['Sample']
            label_name = row['Label']
            
            if sample_name not in df_data.columns:
                print(f"Warning: sample {sample_name} not found in data.csv; skipped")
                continue
            
            # note
            sample_data = df_data[sample_name].values.astype(np.float32)
            
            # note
            if self.use_log:
                sample_data = np.log10(sample_data + 1)
            
            self.samples.append(sample_data)
            self.labels.append(self.label_to_idx[label_name])
        
        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels)
        
        # note
        self.norm_mean = None
        self.norm_std = None
        if self.normalize:
            # note
            if self.external_norm_mean is not None and self.external_norm_std is not None:
                self.norm_mean = self.external_norm_mean
                self.norm_std = self.external_norm_std
                print(f"  Using training normalization parameters")
            else:
                # note
                self.norm_mean = self.samples.mean(axis=0).astype(np.float32)
                self.norm_std = self.samples.std(axis=0).astype(np.float32)
                # note
                self.norm_std[self.norm_std == 0] = 1.0
                print(f"  Computing training normalization parameters")
            
            self.samples = (self.samples - self.norm_mean) / self.norm_std
        
        transform_info = []
        if self.use_log:
            transform_info.append("log10")
        if self.normalize:
            transform_info.append("normalized")
        transform_str = " + ".join(transform_info) if transform_info else "raw"
        
        print(f"Loaded dataset: {self.data_dir}")
        print(f"  Samples: {len(self.samples)}")
        print(f"  Feature dimension: {self.samples.shape[1]}")
        print(f"  Class distribution: {dict(zip(self.class_names, np.bincount(self.labels)))}")
        print(f"  Data processing: {transform_str}")
        print(f"  Data range: [{self.samples.min():.2f}, {self.samples.max():.2f}]")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = torch.FloatTensor(self.samples[idx])
        label = torch.LongTensor([self.labels[idx]])[0]
        
        # note
        if hasattr(self, 'augment') and self.augment:
            noise = torch.randn_like(sample) * self.noise_std
            sample = sample + noise
        
        return sample, label


def get_dataloaders(config):
    """Create train and validation data loaders"""
    
    # note
    train_dataset = GeneExpressionDataset(
        config.train_dir, 
        use_log=config.use_log_transform,
        normalize=config.normalize_data,
        augment=config.use_augmentation,
        noise_std=config.augmentation_noise_std
    )
    
    # note
    val_dataset = GeneExpressionDataset(
        config.val_dir,
        use_log=config.use_log_transform,
        normalize=config.normalize_data,
        augment=False,  # note
        noise_std=0.0,
        norm_mean=train_dataset.norm_mean,  # note
        norm_std=train_dataset.norm_std      # note
    )
    
    # note
    if train_dataset.class_names != val_dataset.class_names:
        raise ValueError(f"Train and validation classes do not match！\ntrain set: {train_dataset.class_names}\nvalidation set: {val_dataset.class_names}")
    
    # note
    use_cuda = torch.cuda.is_available()
    
    # note
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda
    )
    
    # note
    normalization_params = {
        'mean': train_dataset.norm_mean,
        'std': train_dataset.norm_std,
        'use_log_transform': config.use_log_transform,
        'normalize_data': config.normalize_data,
        'class_names': train_dataset.class_names,
        'num_classes': len(train_dataset.class_names)
    }
    
    return train_loader, val_loader, normalization_params
