"""
Configuration file for tunable parameters
"""

class Config:
    # note
    train_dir = "dataset/train"
    val_dir = "dataset/val"
    
    # note
    # note
    use_log_transform = True   # note
    
    # note
    normalize_data = True      # note
    
    # note
    use_augmentation = True    # note
    augmentation_noise_std = 0.03  # note
    
    # note
    # note
    
    # note
    d_model = 256              # note
    num_heads = 8              # note
    dropout_attn = 0.1         # note
    
    # note
    cnn_channels = [256, 128, 64]  # note
    kernel_size = 5            # note
    dropout_cnn = 0.3          # note
    
    # note
    batch_size = 8            # note
    num_epochs = 100           # note
    learning_rate = 0.001      # note
    weight_decay = 1e-4        # note
    
    # note
    # note
    use_class_weights = False   # note
    
    # note
    use_focal_loss = False    # note
    focal_gamma = 2.0          # note
                               # note
                               # note
                               # note
    
    # note
    patience = 50              # note
    min_delta = 0.001          # note
    
    # note
    scheduler_patience = 5     # note
    scheduler_factor = 0.5     # note
    
    # note
    seed = 42                  # note
    device = "cpu"             # note
    save_dir = "checkpoints"   # note
    log_dir = "logs"           # note
