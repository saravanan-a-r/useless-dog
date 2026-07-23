"""
RegressionHead — converts transformer output to 9 dog parameters.

Steps:
    1. Global average pooling across sequence dim → (batch, 64)
    2. Linear(64 → 32) → SiLU → Dropout
    3. Linear(32 → 9)  → tanh  → values in (-1, 1)
    4. Post-process: rescale [0,1] params from (-1,1) → (0,1)

Output parameter order:
    0: mouth    [-1, 1]   frown ↔ smile
    1: eyebrow  [-1, 1]   angry ↔ raised
    2: eyelid   [ 0, 1]   open ↔ closed
    3: pupil    [ 0, 1]   small ↔ dilated
    4: ear      [-1, 1]   perked ↔ droopy
    5: tail     [ 0, 1]   still ↔ wagging
    6: tongue   [ 0, 1]   hidden ↔ out
    7: blush    [ 0, 1]   none ↔ visible
    8: tilt     [-1, 1]   left ↔ right
"""

import torch
import torch.nn as nn


# Indices of parameters that are [0, 1] range (cannot be negative)
ZERO_ONE_PARAMS = [2, 3, 5, 6, 7]   # eyelid, pupil, tail, tongue, blush

# Parameter names for reference
PARAM_NAMES = ["mouth", "eyebrow", "eyelid", "pupil", "ear", "tail", "tongue", "blush", "tilt"]


class RegressionHead(nn.Module):
    """
    Takes transformer output (batch, seq_len, embed_dim) and
    produces 9 float parameters (batch, 9).

    Args:
        embed_dim  : input dimension from transformer (64)
        hidden_dim : intermediate dimension (32)
        num_params : number of output parameters (9)
        dropout    : dropout rate
    """

    def __init__(
        self,
        embed_dim:  int = 64,
        hidden_dim: int = 32,
        num_params: int = 9,
        dropout:    float = 0.1,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_params),
            nn.Tanh(),   # constrains all outputs to (-1, 1)
        )

        # Register which indices need rescaling to [0, 1]
        self.register_buffer(
            "zero_one_mask",
            torch.tensor([i in ZERO_ONE_PARAMS for i in range(num_params)])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, embed_dim) — transformer output

        Returns: (batch, 9) — all values in correct ranges
        """
        # Step 1: Global average pool across sequence dimension
        # Average all token vectors (including state token) into one
        x = x.mean(dim=1)          # (batch, embed_dim)

        # Step 2 & 3: Linear layers + tanh
        x = self.net(x)            # (batch, 9)  values in (-1, 1)

        # Step 4: Rescale [0,1] params from (-1,1) → (0,1)
        # Formula: (tanh_val + 1) / 2
        x = torch.where(
            self.zero_one_mask,    # condition: is this a [0,1] param?
            (x + 1) / 2,          # yes → rescale to [0, 1]
            x,                     # no  → keep as (-1, 1)
        )

        return x                   # (batch, 9)

    def to_named_dict(self, params: torch.Tensor) -> dict:
        """
        Convert a (9,) parameter tensor to a named dictionary.
        Useful for inference output.

        Example:
            { "mouth": 0.82, "eyebrow": 0.21, "eyelid": 0.14, ... }
        """
        assert params.dim() == 1 and params.size(0) == 9
        return {name: round(params[i].item(), 4) for i, name in enumerate(PARAM_NAMES)}
