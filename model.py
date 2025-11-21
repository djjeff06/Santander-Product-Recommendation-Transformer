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
        attn_out, _ = self.multihead_attention(x, x, x, key_padding_mask=padding_mask)
        x = self.layer_norm1(attn_out + residual)

        # Feedforward + residual + layernorm
        residual = x
        x = self.feedforward(x)
        x = self.dropout(x)
        x = self.layer_norm2(x + residual)
        return x

# -------------------------
# Transformer Classifier
# -------------------------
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

        # Transformer encoder layers
        for encoder in self.transformer_encoders:
            x = encoder(x, padding_mask=padding_mask)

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
        return out