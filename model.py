import torch
import torch.nn as nn
import numpy as np

class TransformerEncoderBlock(nn.Module):
    def __init__(self, input_size, num_heads=8, n_embedding=128, dropout=0.3):
        super(TransformerEncoderBlock, self).__init__()
        self.multihead_attention = nn.MultiheadAttention(n_embedding, num_heads, dropout=dropout)
        self.layer_norm = nn.LayerNorm(n_embedding)
        self.feedforward_layer = nn.Sequential(
            nn.Linear(n_embedding, n_embedding*4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_embedding*4, n_embedding)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, embedding, key_padding_mask, device):
        positional_encoding = compute_positional_encoding(len(embedding[0]), len(embedding[0][0]))
        embedding = embedding + torch.from_numpy(positional_encoding.astype(np.float32)).to(device)

        residual = embedding
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.T
        embedding, attn_weights = self.multihead_attention(embedding, embedding, embedding, key_padding_mask=key_padding_mask)
        embedding += residual
        embedding = self.layer_norm(embedding)
        
        residual = embedding
        embedding = self.feedforward_layer(embedding)
        embedding = self.dropout(embedding)
        embedding += residual
        embedding = self.layer_norm(embedding)
        
        return embedding

def compute_positional_encoding(max_len, d_model):
    position = np.arange(max_len)[:, np.newaxis]
    angle_rads = position / np.power(10000, (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / np.float32(d_model))
    
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    
    pos_encoding = angle_rads[np.newaxis, ...]
    
    return pos_encoding