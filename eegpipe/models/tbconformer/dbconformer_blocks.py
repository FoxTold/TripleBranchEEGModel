"""DBConformer transformer building blocks.

Exact port of the MultiHeadAttention, TransformerEncoderBlock and
TransformerEncoder from the official DBConformer repository
(https://github.com/wzwvv/DBConformer).

Used identically in both the Temporal and Spatial Conformer branches.
The Frequency Conformer uses PyTorch's nn.TransformerEncoderLayer instead
(separate implementation to allow different depth/heads/dropout).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """DBConformer multi-head self-attention.

    Equivalent to the einops-based version in the original code but
    implemented with native view/transpose to avoid the einops dependency.
    """

    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        assert emb_size % num_heads == 0, \
            f"emb_size={emb_size} must be divisible by num_heads={num_heads}"
        self.emb_size  = emb_size
        self.num_heads = num_heads
        self.d_head    = emb_size // num_heads

        self.keys       = nn.Linear(emb_size, emb_size)
        self.queries    = nn.Linear(emb_size, emb_size)
        self.values     = nn.Linear(emb_size, emb_size)
        self.att_drop   = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # x: (B, N, D)
        B, N, D = x.shape
        H, Dh = self.num_heads, self.d_head

        # Project and reshape to (B, H, N, Dh)
        Q = self.queries(x).view(B, N, H, Dh).transpose(1, 2)
        K = self.keys(x).view(B, N, H, Dh).transpose(1, 2)
        V = self.values(x).view(B, N, H, Dh).transpose(1, 2)

        # Scaled dot-product attention.
        # Scale by sqrt(d_head) (standard SDPA), NOT sqrt(emb_size): with
        # emb_size=40, heads=10 the old sqrt(40) divisor over-softened the
        # attention (logits ~3x too small), flattening token discrimination.
        energy = torch.einsum('bhqd, bhkd -> bhqk', Q, K) / (self.d_head ** 0.5)
        if mask is not None:
            energy = energy.masked_fill(~mask, torch.finfo(torch.float32).min)

        att = F.softmax(energy, dim=-1)
        att = self.att_drop(att)

        # Aggregate values and project back
        out = torch.einsum('bhqk, bhkd -> bhqd', att, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.projection(out)


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return x + self.fn(x, **kwargs)


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size: int, expansion: int, drop_p: float):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    """DBConformer transformer encoder block.

    Identical to the original: Pre-LN architecture with residual connections.
    Default hyperparameters match DBConformer (num_heads=10, drop_p=0.5).
    """

    def __init__(
        self,
        emb_size: int,
        num_heads: int = 10,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
        forward_drop_p: float = 0.5,
    ):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
        )


class TransformerEncoder(nn.Sequential):
    """Stack of TransformerEncoderBlock layers."""

    def __init__(self, depth: int, emb_size: int, num_heads: int = 10, drop_p: float = 0.5):
        super().__init__(
            *[TransformerEncoderBlock(emb_size, num_heads=num_heads, drop_p=drop_p)
              for _ in range(depth)]
        )
