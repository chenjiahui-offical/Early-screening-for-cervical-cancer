"""
Self-Attention + 1D-CNN model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention module"""
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.size()
        
        # Linear projections
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        return output, attn_weights


class Conv1DBlock(nn.Module):
    """1D convolution block"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.3):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class LearnableGrouping(nn.Module):
    """Learnable protein grouping with partial sharing
    
    Use a shared projection, then extract group-specific features
    Fewer parameters with stable training while retaining group specificity
    """
    def __init__(self, input_dim, n_groups, group_dim):
        super().__init__()
        self.n_groups = n_groups
        self.group_dim = group_dim
        
        # note
        self.shared_projection = nn.Linear(input_dim, 128)
        
        # note
        self.group_projections = nn.ModuleList([
            nn.Linear(128, group_dim) for _ in range(n_groups)
        ])
        
    def forward(self, x):
        # x: (batch, input_dim)
        batch_size = x.size(0)
        
        # note
        x = self.shared_projection(x)  # (batch, 128)
        
        # note
        group_features = []
        for group_proj in self.group_projections:
            group_feat = group_proj(x)  # (batch, group_dim)
            group_features.append(group_feat)
        
        # note
        x = torch.stack(group_features, dim=1)  # (batch, n_groups, group_dim)
        
        # note
        group_norms = torch.norm(x, dim=-1)  # (batch, n_groups)
        group_weights = F.softmax(group_norms, dim=-1)  # (batch, n_groups)
        
        return x, group_weights


class AttentionCNNClassifier(nn.Module):
    """Self-Attention + 1D-CNN classifier with learnable grouping"""
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # note
        self.num_groups = 16  # note
        self.group_dim = config.d_model // self.num_groups  # note
        
        # note
        self.grouping = LearnableGrouping(
            input_dim=config.input_dim,
            n_groups=self.num_groups,
            group_dim=self.group_dim
        )
        
        # Layer Normalization
        self.ln1 = nn.LayerNorm(self.group_dim)
        
        # note
        self.intra_group_attention = MultiHeadSelfAttention(
            self.group_dim, 
            config.num_heads, 
            config.dropout_attn
        )
        
        # note
        self.ln2 = nn.LayerNorm(self.group_dim)
        
        # note
        self.cnn_blocks = nn.ModuleList()
        in_channels = self.group_dim
        for out_channels in config.cnn_channels:
            self.cnn_blocks.append(
                Conv1DBlock(in_channels, out_channels, config.kernel_size, config.dropout_cnn)
            )
            in_channels = out_channels
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # note
        self.classifier = nn.Sequential(
            nn.Linear(config.cnn_channels[-1], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_cnn),
            nn.Linear(128, config.num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: (batch_size, input_dim)
        batch_size = x.size(0)
        
        # note
        x, group_assignment = self.grouping(x)  # (batch, num_groups, group_dim)
        
        # Layer Norm
        x = self.ln1(x)
        
        # note
        attn_out, attn_weights = self.intra_group_attention(x)
        x = x + attn_out  # Residual connection
        x = self.ln2(x)
        
        # note
        x = x.transpose(1, 2)  # (batch, group_dim, num_groups)
        
        # note
        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)
        
        # Global Average Pooling
        x = self.gap(x).squeeze(-1)  # (batch, cnn_channels[-1])
        
        # note
        logits = self.classifier(x)
        
        return logits, attn_weights


def count_parameters(model):
    """Count model parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
