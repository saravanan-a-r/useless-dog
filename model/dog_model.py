"""
DogEmotionModel — full model combining all pieces.

forward(input_ids, attention_mask, previous_state) → (batch, 9)

Pipeline:
    1. Embeddings:      token IDs + previous state → (batch, 33, 64)
    2. Transformer:     context-aware encoding     → (batch, 33, 64)
    3. RegressionHead:  pool + project             → (batch, 9)

Also provides:
    - export_onnx()  : export model to ONNX format
    - save()         : save PyTorch checkpoint
    - load()         : load PyTorch checkpoint
    - param_count()  : total trainable parameters
"""

import os
import torch
import torch.nn as nn

from .embeddings import DogModelEmbeddings
from .transformer import MiniTransformerEncoder
from .regression_head import RegressionHead, PARAM_NAMES


class DogEmotionModel(nn.Module):
    """
    Full end-to-end model.

    Args:
        vocab_size  : total unified vocab size (from HybridTokenizer)
        embed_dim   : embedding dimension (64)
        num_heads   : attention heads (4)
        num_layers  : transformer layers (3)
        ff_dim      : feedforward hidden dim (128)
        max_seq_len : max token sequence length (32)
        state_dim   : number of state floats (9)
        dropout     : dropout rate (0.1)
    """

    def __init__(
        self,
        vocab_size:  int   = 1155,
        embed_dim:   int   = 64,
        num_heads:   int   = 4,
        num_layers:  int   = 3,
        ff_dim:      int   = 128,
        max_seq_len: int   = 32,
        state_dim:   int   = 9,
        dropout:     float = 0.1,
    ):
        super().__init__()

        self.config = {
            "vocab_size":  vocab_size,
            "embed_dim":   embed_dim,
            "num_heads":   num_heads,
            "num_layers":  num_layers,
            "ff_dim":      ff_dim,
            "max_seq_len": max_seq_len,
            "state_dim":   state_dim,
            "dropout":     dropout,
        }

        self.embeddings = DogModelEmbeddings(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_seq_len=max_seq_len,
            state_dim=state_dim,
            dropout=dropout,
        )

        self.transformer = MiniTransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
        )

        self.regression_head = RegressionHead(
            embed_dim=embed_dim,
            hidden_dim=32,
            num_params=state_dim,
            dropout=dropout,
        )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids:      torch.Tensor,  # (batch, max_seq_len)
        attention_mask: torch.Tensor,  # (batch, max_seq_len)
        previous_state: torch.Tensor,  # (batch, 9)
    ) -> torch.Tensor:
        """
        Returns predicted parameters: (batch, 9)
        All values in correct ranges:
            mouth, eyebrow, ear, tilt  → [-1, 1]
            eyelid, pupil, tail, tongue, blush → [0, 1]
        """
        # Step 1: Embed tokens + state → (batch, 1+seq_len, embed_dim)
        x = self.embeddings(input_ids, previous_state)

        # Step 2: Transformer encoding → (batch, 1+seq_len, embed_dim)
        x = self.transformer(x, attention_mask)

        # Step 3: Regression head → (batch, 9)
        x = self.regression_head(x)

        return x

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def predict(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> dict:
        """
        Single sample inference. Returns named dict.

        Example:
            { "mouth": 0.82, "eyebrow": 0.21, "eyelid": 0.14, ... }
        """
        self.eval()
        with torch.no_grad():
            params = self.forward(input_ids, attention_mask, previous_state)
        return self.regression_head.to_named_dict(params[0])

    def param_count(self) -> dict:
        """Returns parameter counts per submodule and total."""
        counts = {
            "embeddings":       sum(p.numel() for p in self.embeddings.parameters()),
            "transformer":      sum(p.numel() for p in self.transformer.parameters()),
            "regression_head":  sum(p.numel() for p in self.regression_head.parameters()),
        }
        counts["total"] = sum(counts.values())
        return counts

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save model weights and config to a .pt checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "DogEmotionModel":
        """Load model from a .pt checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Model loaded from {path}")
        return model

    # ------------------------------------------------------------------
    # ONNX Export
    # ------------------------------------------------------------------

    def export_onnx(self, path: str, max_seq_len: int = 32) -> None:
        """
        Export model to ONNX format for browser deployment.

        Exported model accepts:
            input_ids      : int64 (batch, max_seq_len)
            attention_mask : int64 (batch, max_seq_len)
            previous_state : float32 (batch, 9)

        Output:
            params         : float32 (batch, 9)
        """
        self.eval()

        # Dummy inputs for tracing
        dummy_input_ids      = torch.zeros(1, max_seq_len, dtype=torch.long)
        dummy_attention_mask = torch.ones(1, max_seq_len, dtype=torch.long)
        dummy_previous_state = torch.zeros(1, 9, dtype=torch.float32)

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        torch.onnx.export(
            self,
            (dummy_input_ids, dummy_attention_mask, dummy_previous_state),
            path,
            input_names=["input_ids", "attention_mask", "previous_state"],
            output_names=["params"],
            dynamic_axes={
                "input_ids":      {0: "batch"},
                "attention_mask": {0: "batch"},
                "previous_state": {0: "batch"},
                "params":         {0: "batch"},
            },
            opset_version=17,
        )
        print(f"ONNX model exported to {path}")
