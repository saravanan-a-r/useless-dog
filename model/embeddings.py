"""
DogModelEmbeddings — two embedding paths combined into one sequence.

Path 1: Token Embedding
    token IDs → 64d vectors via nn.Embedding
    + learned positional vectors added on top

Path 2: State Embedding
    9 state floats → 64d vector via nn.Linear(9, 64)
    This represents "where the dog currently is"
    Prepended as position 0 in the sequence

Combined output: (batch, 1 + seq_len, 64)
    Position 0       = state token  (current dog state)
    Position 1 to N  = text tokens  (user command)
"""

import torch
import torch.nn as nn

from .positional_encoding import LearnedPositionalEmbedding


class DogModelEmbeddings(nn.Module):
    """
    Combines token embeddings and state embeddings into one sequence
    for the transformer encoder to process.

    Args:
        vocab_size  : total number of tokens in unified vocab
        embed_dim   : embedding dimension (64)
        max_seq_len : maximum text sequence length (32)
        state_dim   : number of state floats (9)
        dropout     : dropout rate applied after embedding
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        max_seq_len: int = 32,
        state_dim: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Path 1: Token embedding lookup table
        # Maps each token ID to a 64d vector
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Learned positional embedding — one vector per position
        self.positional_embedding = LearnedPositionalEmbedding(max_seq_len, embed_dim)

        # Path 2: State embedding
        # Projects 9 floats into 64d embedding space
        self.state_embedding = nn.Linear(state_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim

    def forward(
        self,
        input_ids: torch.Tensor,      # (batch, seq_len)  — token IDs
        previous_state: torch.Tensor, # (batch, 9)        — current dog state
    ) -> torch.Tensor:
        """
        Returns combined embedding: (batch, 1 + seq_len, embed_dim)

        Layout:
            [:, 0,   :] = state token  (from previous_state)
            [:, 1:,  :] = text tokens  (from input_ids)
        """
        # --- Path 1: Token + positional embeddings ---
        token_embeds = self.token_embedding(input_ids)          # (batch, seq_len, 64)
        pos_embeds   = self.positional_embedding(input_ids)     # (batch, seq_len, 64)
        text_embeds  = self.dropout(token_embeds + pos_embeds)  # (batch, seq_len, 64)

        # --- Path 2: State embedding ---
        # previous_state: (batch, 9) → (batch, 64) → (batch, 1, 64)
        state_embed = self.state_embedding(previous_state)      # (batch, 64)
        state_embed = self.dropout(state_embed)
        state_embed = state_embed.unsqueeze(1)                  # (batch, 1, 64)

        # --- Combine: state token first, then text tokens ---
        combined = torch.cat([state_embed, text_embeds], dim=1) # (batch, 1+seq_len, 64)

        return combined
