import torch
import torch.nn as nn
import numpy as np

# -------------------------
# Positional Encoding
# -------------------------
def compute_positional_encoding(seq_len, d_model, device):
    position = np.arange(seq_len)[:, np.newaxis]             # (seq_len, 1)
    div_term = np.power(10000, (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / d_model)
    angle_rads = position / div_term

    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    pos_encoding = torch.from_numpy(angle_rads.astype(np.float32)).unsqueeze(0).to(device)  # (1, seq_len, d_model)
    return pos_encoding

# -------------------------
# Transformer Encoder Block
# -------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, n_embedding=128, num_heads=8, dropout=0.2):
        super().__init__()
        self.multihead_attention = nn.MultiheadAttention(n_embedding, num_heads, dropout=dropout, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(n_embedding)
        self.feedforward = nn.Sequential(
            nn.Linear(n_embedding, n_embedding * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_embedding * 4, n_embedding)
        )
        self.layer_norm2 = nn.LayerNorm(n_embedding)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        # Add residual + layernorm for attention
        residual = x
        attn_out, attn_weights = self.multihead_attention(x, x, x, key_padding_mask=padding_mask, average_attn_weights=False)
        x = self.layer_norm1(attn_out + residual)

        # Feedforward + residual + layernorm
        residual = x
        x = self.feedforward(x)
        x = self.dropout(x)
        x = self.layer_norm2(x + residual)
        return x, attn_weights

# -------------------------
# Transformer Classifier
# -------------------------
'''
class Classifier(nn.Module):
    def __init__(self, input_size, n_embedding=128, num_heads=8, num_layers=2, num_classes=24, dropout=0.2):
        super().__init__()
        self.embedding = nn.Linear(input_size, n_embedding)
        self.transformer_encoders = nn.ModuleList([
            TransformerEncoderBlock(n_embedding, num_heads, dropout) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(n_embedding, num_classes)
        self.activation = nn.Sigmoid()  # for multi-label classification

    def forward(self, x, padding_mask=None, device=None):
        # x: (batch_size, seq_len, input_size)
        x = self.embedding(x)  # (batch_size, seq_len, n_embedding)

        # Positional encoding
        if device is not None:
            seq_len = x.size(1)
            n_embedding = x.size(2)
            pos_enc = compute_positional_encoding(seq_len, n_embedding, device)
            x = x + pos_enc

        all_attn_weights = []
        # Transformer encoder layers
        for encoder in self.transformer_encoders:
            x, attn_weights = encoder(x, padding_mask=padding_mask)
            all_attn_weights.append(attn_weights)

        # Take last valid timestep per customer
        if padding_mask is not None:
            last_indices = padding_mask.sum(dim=1).long() - 1
            batch_indices = torch.arange(x.size(0), device=x.device)
            x = x[batch_indices, last_indices, :]  # (batch_size, n_embedding)
        else:
            x = x[:, -1, :]

        # Output projection
        out = self.output_proj(x)
        out = self.activation(out)
        return out, all_attn_weights
'''
    
class Classifier(nn.Module):
    def __init__(self, input_size, n_embedding=128, num_heads=8, num_layers=2, num_classes=24, dropout=0.2, pooling_strategy='last'):
        super().__init__()
        self.pooling_strategy = pooling_strategy # Store the strategy ('last', 'mean', 'max')
        
        self.embedding = nn.Linear(input_size, n_embedding)
        self.transformer_encoders = nn.ModuleList([
            TransformerEncoderBlock(n_embedding, num_heads, dropout) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(n_embedding, num_classes)
        self.activation = nn.Sigmoid() 

    def forward(self, x, padding_mask=None, device=None):
        # x: (batch_size, seq_len, input_size)
        x = self.embedding(x)  

        # Positional encoding
        if device is not None:
            seq_len = x.size(1)
            n_embedding = x.size(2)
            pos_enc = compute_positional_encoding(seq_len, n_embedding, device)
            x = x + pos_enc

        all_attn_weights = []
        for encoder in self.transformer_encoders:
            x, attn_weights = encoder(x, padding_mask=padding_mask)
            all_attn_weights.append(attn_weights)

        # --- POOLING STRATEGIES ---
        
        # 1. LAST Timestep Pooling (Original)
        if self.pooling_strategy == 'last':
            if padding_mask is not None:
                # padding_mask is True for valid tokens, False for padding (or vice versa depending on your implementation)
                # Assuming padding_mask=True means VALID data (length of valid sequence)
                # If your mask logic is inverted (True = Padding), you need to invert the logic below.
                
                # Standard PyTorch key_padding_mask usually has True for PADDING. 
                # Let's assume your implementation: mask.sum(dim=1) counts valid tokens?
                # If your previous code `padding_mask.sum(dim=1)` worked, then True/1 must mean "Valid Token".
                last_indices = padding_mask.sum(dim=1).long() - 1
                batch_indices = torch.arange(x.size(0), device=x.device)
                x = x[batch_indices, last_indices, :] 
            else:
                x = x[:, -1, :]

        # 2. MEAN Pooling
        elif self.pooling_strategy == 'mean':
            if padding_mask is not None:
                # Expand mask to match feature dim: (batch, seq_len) -> (batch, seq_len, 1)
                mask_expanded = padding_mask.unsqueeze(-1).float()
                
                # Zero out the padded positions so they don't contribute to the sum
                x = x * mask_expanded
                
                # Sum across sequence length
                sum_embeddings = x.sum(dim=1) # (batch, n_embedding)
                
                # Count valid tokens per row to divide correctly
                valid_token_counts = mask_expanded.sum(dim=1).clamp(min=1e-9)
                
                x = sum_embeddings / valid_token_counts
            else:
                x = x.mean(dim=1)

        # 3. MAX Pooling
        elif self.pooling_strategy == 'max':
            if padding_mask is not None:
                # We need to replace padded values with -infinity so they are never chosen as max
                mask_expanded = padding_mask.unsqueeze(-1) # (batch, seq_len, 1)
                
                # Fill padded positions with a very small number
                x = x.masked_fill(~mask_expanded.bool(), -1e9)
                
                x, _ = x.max(dim=1)
            else:
                x, _ = x.max(dim=1)
        
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        # Output projection
        out = self.output_proj(x)
        out = self.activation(out)
        return out, all_attn_weights