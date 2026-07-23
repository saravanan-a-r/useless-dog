"""
MiniTransformerEncoder — built from scratch using PyTorch primitives only.
No HuggingFace, no pretrained weights.

Architecture per layer:
    1. Multi-Head Self-Attention (bidirectional — no causal mask)
    2. Add & LayerNorm  (residual connection)
    3. FeedForward: Linear(64 → 128) → GELU → Linear(128 → 64)
    4. Add & LayerNorm  (residual connection)

Stacked for num_layers=3.

Input:  (batch, seq_len, embed_dim)   seq_len = 1 (state) + 32 (tokens) = 33
Output: (batch, seq_len, embed_dim)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# Scaled Dot-Product Attention
# ------------------------------------------------------------------

class ScaledDotProductAttention(nn.Module):
    """
    Core attention mechanism.

    Steps:
        1. scores = Q × Kᵀ / √d_k
        2. Apply attention mask (optional) — set padding positions to -inf
        3. weights = softmax(scores)
        4. output = weights × V

    Q, K, V shapes: (batch, num_heads, seq_len, head_dim)
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Q: torch.Tensor,               # (batch, heads, seq_len, head_dim)
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor = None,     # (batch, 1, 1, seq_len) — True where PAD
    ) -> torch.Tensor:

        d_k = Q.size(-1)  # head_dim

        # Step 1: Raw attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        # scores: (batch, heads, seq_len, seq_len)

        # Step 2: Mask padding positions with -inf so softmax gives ~0
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # Step 3: Softmax over last dim → attention weights
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # Step 4: Weighted sum of values
        output = torch.matmul(weights, V)  # (batch, heads, seq_len, head_dim)

        return output


# ------------------------------------------------------------------
# Multi-Head Self-Attention
# ------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """
    Runs num_heads parallel attention operations.

    Steps:
        1. Project input into Q, K, V using linear layers
        2. Split into num_heads heads
        3. Run scaled dot-product attention on each head
        4. Concatenate heads
        5. Project back to embed_dim
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads  # 64 / 4 = 16

        # Single linear projection for Q, K, V combined (more efficient)
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)

        # Output projection after concatenating heads
        self.W_o = nn.Linear(embed_dim, embed_dim)

        self.attention = ScaledDotProductAttention(dropout)

    def forward(
        self,
        x: torch.Tensor,           # (batch, seq_len, embed_dim)
        mask: torch.Tensor = None, # (batch, 1, 1, seq_len)
    ) -> torch.Tensor:

        batch, seq_len, _ = x.shape

        # Step 1: Project to Q, K, V
        Q = self.W_q(x)  # (batch, seq_len, embed_dim)
        K = self.W_k(x)
        V = self.W_v(x)

        # Step 2: Split into heads → (batch, heads, seq_len, head_dim)
        Q = Q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Step 3: Attention per head
        attn_output = self.attention(Q, K, V, mask)
        # attn_output: (batch, heads, seq_len, head_dim)

        # Step 4: Concatenate heads → (batch, seq_len, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, seq_len, self.embed_dim)

        # Step 5: Output projection
        return self.W_o(attn_output)  # (batch, seq_len, embed_dim)


# ------------------------------------------------------------------
# FeedForward Network
# ------------------------------------------------------------------

class FeedForward(nn.Module):
    """
    Two-layer MLP applied independently to each token position.

    Linear(64 → 128) → GELU → Dropout → Linear(128 → 64)

    GELU is smoother than ReLU and used in BERT/GPT — better for
    learning subtle distinctions between emotion intensities.
    """

    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------------
# Single Transformer Layer
# ------------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):
    """
    One complete transformer encoder layer:

        x → Attention → x + residual → LayerNorm
          → FeedForward → x + residual → LayerNorm
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention   = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.feedforward = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1       = nn.LayerNorm(embed_dim)
        self.norm2       = nn.LayerNorm(embed_dim)
        self.dropout     = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,           # (batch, seq_len, embed_dim)
        mask: torch.Tensor = None,
    ) -> torch.Tensor:

        # --- Attention block with residual ---
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))  # Add & Norm

        # --- FeedForward block with residual ---
        ff_out = self.feedforward(x)
        x = self.norm2(x + self.dropout(ff_out))    # Add & Norm

        return x


# ------------------------------------------------------------------
# Full Transformer Encoder (stacked layers)
# ------------------------------------------------------------------

class MiniTransformerEncoder(nn.Module):
    """
    Stacks num_layers TransformerEncoderLayers.

    Also builds the attention mask from the attention_mask tensor
    produced by the HybridTokenizer (1=real, 0=padding).

    Input:  (batch, seq_len, embed_dim)
    Output: (batch, seq_len, embed_dim)
    """

    def __init__(
        self,
        embed_dim:  int = 64,
        num_heads:  int = 4,
        num_layers: int = 3,
        ff_dim:     int = 128,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

    def _build_mask(
        self,
        attention_mask: torch.Tensor,  # (batch, seq_len)  1=real, 0=pad
        has_state_token: bool = True,
    ) -> torch.Tensor:
        """
        Convert tokenizer attention_mask to transformer mask format.

        Transformer needs: True where we want to IGNORE (padding).

        Also prepends a 1 for the state token (position 0) since it
        is always real and should never be masked.

        Output: (batch, 1, 1, seq_len+1) — broadcastable across heads
        """
        if has_state_token:
            # State token is always real → prepend 1 for each batch item
            state_col = torch.ones(
                attention_mask.size(0), 1,
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([state_col, attention_mask], dim=1)

        # Invert: 0=pad → True (ignore), 1=real → False (attend)
        mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
        return mask  # (batch, 1, 1, seq_len+1)

    def forward(
        self,
        x: torch.Tensor,                        # (batch, seq_len, embed_dim)
        attention_mask: torch.Tensor = None,    # (batch, seq_len) from tokenizer
    ) -> torch.Tensor:

        mask = None
        if attention_mask is not None:
            mask = self._build_mask(attention_mask)

        for layer in self.layers:
            x = layer(x, mask)

        return x  # (batch, seq_len, embed_dim)
