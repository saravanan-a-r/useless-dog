"""
Learned Positional Embedding.

Instead of a fixed sinusoidal formula, we let the model learn the best
position vectors during training via a standard nn.Embedding layer.

Each position (0 to max_seq_len-1) gets its own trainable 64d vector.
These vectors are added to the token embeddings so the transformer
knows the order of tokens in the sequence.
"""

import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """
    Assigns a learnable vector to each position in the sequence.

    Input:  (batch, seq_len)         ← token IDs
    Output: (batch, seq_len, embed_dim) ← positional vectors to ADD to token embeddings
    """

    def __init__(self, max_seq_len: int, embed_dim: int):
        super().__init__()
        # One learnable vector per position
        self.embedding = nn.Embedding(max_seq_len, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) — token IDs (used only to get seq_len)
        Returns positional embeddings of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len = x.shape

        # Create position indices: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device)

        # Expand to batch: (seq_len,) → (batch, seq_len)
        positions = positions.unsqueeze(0).expand(batch_size, -1)

        return self.embedding(positions)  # (batch, seq_len, embed_dim)
