"""Temporal Conformer branch (T-Con) — DBConformer-identical implementation.

Architecture mirrors DBConformer's PatchEmbeddingTemporal + TransformerEncoder:

    Stem:
        (B, C, T)
        → Conv1d(C, D, 1)  + BN         [pointwise spatial mix]
        → Conv1d(D, D, k, groups=D) + BN [depthwise temporal filter]
        → GELU
        → AvgPool1d(patch_size)           [→ P temporal patches]
        → Dropout(0.5)
        → (B, D, P)

    PatchEmbeddingTemporal:
        Stem(x) → permute → (B, P, D)

    TransformerEncoder:  depth=5, heads=10  (DBConformer defaults)
        (B, P, D) + pos_enc → Transformer → mean pool → (B, D)

Input:  (B, C, T)
Output: (B, D)

Reference: https://github.com/wzwvv/DBConformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import TBConformerConfig
from .dbconformer_blocks import TransformerEncoder


def _init_weights(m: nn.Module) -> None:
    """DBConformer weight initialisation."""
    if isinstance(m, nn.Linear):
        # std=0.02 (standard transformer init) instead of 0.01: the tiny 0.01
        # std started the Q/K/V projections near zero, so attention barely
        # differentiated tokens early and converged slowly on small EEG data.
        torch.nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv1d):
        torch.nn.init.trunc_normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class _ConvBN(nn.Module):
    """Conv1d + optional BN + optional activation."""

    def __init__(self, conv: nn.Conv1d, bn: nn.BatchNorm1d = None, act=None):
        super().__init__()
        self.conv = conv
        self.bn   = bn
        self.act  = act
        if bn is not None:
            self.conv.bias = None   # BN absorbs bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn  is not None: x = self.bn(x)
        if self.act is not None: x = self.act(x)
        return x


class Stem(nn.Module):
    """DBConformer Stem block.

    1. Pointwise Conv1d (C → D*radix): spatial channel mixing
    2. Depthwise temporal Conv1d per radix branch (with progressively halved kernels)
    3. Sum + GELU  (InterFre in DBConformer)
    4. AvgPool1d(patch_size): create temporal patches
    5. Dropout

    With default radix=1:
        (B, C, T) → (B, D, T) → (B, D, P)  where P = T / patch_size
    """

    def __init__(
        self,
        in_channels: int,       # C (number of EEG electrodes)
        out_channels: int,      # D (embedding dimension)
        kernel_size: int = 63,
        patch_size: int = 125,
        radix: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.radix        = radix
        mid_channels      = out_channels * radix

        # Pointwise spatial mix: C → D*radix
        self.sconv = _ConvBN(
            nn.Conv1d(in_channels, mid_channels, 1, bias=False, groups=radix),
            bn=nn.BatchNorm1d(mid_channels),
        )

        # Depthwise temporal filters, one per radix (progressively smaller kernel)
        self.tconv = nn.ModuleList()
        k = kernel_size
        for _ in range(radix):
            self.tconv.append(_ConvBN(
                nn.Conv1d(out_channels, out_channels, k, stride=1,
                          groups=out_channels, padding=k // 2, bias=False),
                bn=nn.BatchNorm1d(out_channels),
            ))
            k //= 2

        self.pool    = nn.AvgPool1d(patch_size, stride=patch_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.sconv(x)                                   # (B, D*radix, T)
        branches = torch.split(x, self.out_channels, dim=1)  # radix × (B, D, T)
        branches = [conv(b) for b, conv in zip(branches, self.tconv)]
        out = sum(branches)                                  # (B, D, T)
        out = F.gelu(out)
        out = self.pool(out)                                 # (B, D, P)
        out = self.dropout(out)
        return out


class TemporalAttentionPool(nn.Module):
    """Softmax-weighted aggregation over the P temporal-patch tokens → (B, D).

    Mirrors the attention pooling already used in the spatial and frequency
    branches.  Lets the model weight the informative patches (e.g. the ERD/ERS
    window after cue onset) instead of flat-averaging all P patches.
    """

    def __init__(self, emb_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.Tanh(),
            nn.Linear(emb_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, D)
        weights = torch.softmax(self.attn(x), dim=1)   # (B, P, 1)
        return (weights * x).sum(dim=1)                 # (B, D)


class TemporalConformer(nn.Module):
    """Temporal Conformer — DBConformer-identical patch embedding + transformer.

    Pipeline:
        Stem(x)               → (B, D, P)
        permute               → (B, P, D)
        + pos_enc
        TransformerEncoder    → (B, P, D)   [depth=5]
        TemporalAttentionPool → (B, D)
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        C, D, P = cfg.n_channels, cfg.D, cfg.t_n_patches

        self.stem = Stem(
            in_channels=C,
            out_channels=D,
            kernel_size=cfg.t_kernel_size,
            patch_size=cfg.t_patch_size,
            radix=cfg.t_radix,
            dropout=cfg.t_dropout,
        )

        self.pos_enc = nn.Parameter(torch.zeros(1, P, D))
        torch.nn.init.trunc_normal_(self.pos_enc, std=0.02)

        self.transformer = TransformerEncoder(
            depth=cfg.t_depth,
            emb_size=D,
            num_heads=cfg.t_heads,
            drop_p=cfg.dropout_transformer,
        )

        self.attn_pool = TemporalAttentionPool(D)

        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.stem(x)            # (B, D, P)
        x = x.permute(0, 2, 1)     # (B, P, D)
        x = x + self.pos_enc
        x = self.transformer(x)    # (B, P, D)
        return self.attn_pool(x)   # (B, D)
