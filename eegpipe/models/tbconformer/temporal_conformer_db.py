"""Faithful port of DBConformer's temporal branch (T-Conformer).

This is the ABLATION REFERENCE for `temporal_conformer.TemporalConformer`,
which is a port of the same branch with a different pooling layer and retuned
attention.  Everything here is a line-for-line transcription of
`models/DBConformer.py` from https://github.com/wzwvv/DBConformer, assembled
into a self-contained branch module with the same (B, C, T) -> (B, D)
interface as the rest of this repo.  It is the temporal twin of
`spatial_conformer_db.SpatialFromDBConformer`.

Where the original lives, for verification:

    Conv / InterFre / Stem          DBConformer.py:120-173
    PatchEmbeddingTemporal          DBConformer.py:150-192
    _init_weights (std 0.01)        DBConformer.py:163-172
    pos_embedding_temporal          DBConformer.py:330   randn(1, P, D)
    temporal_transformer            DBConformer.py:333   TransformerEncoder(5, 40)
    mean pooling of T-features      DBConformer.py:375   x_t.mean(dim=1)

Differences from `TemporalConformer` (i.e. what this ablation tests):

    1. Pooling.  Original: uniform mean over the P patch tokens.  Ours: learned
       attention pooling (Linear -> Tanh -> Linear -> softmax -> weighted sum),
       the same layer the spatial and frequency branches use.  This is the only
       STRUCTURAL difference; the Stem is identical in both.
    2. Attention scaling.  Original divides the energy by sqrt(emb_size)
       (sqrt(40) ~ 6.32); ours divides by sqrt(d_head) (sqrt(8) ~ 2.83).
    3. Heads / dropout.  The original's TransformerEncoder never forwards
       num_heads or drop_p, so the temporal transformer is always heads=10,
       drop_p=0.5.  Ours uses cfg.t_heads=5, cfg.dropout_transformer.
    4. Positional encoding init.  Original: randn -> std 1.0.  Ours:
       trunc_normal_(std=0.02).
    5. Weight init.  The original applies trunc_normal_(std=0.01) to the Stem
       only (the .apply lives in PatchEmbeddingTemporal, which owns nothing
       else).  Ours applies std=0.02 to the whole branch, Q/K/V included.

The transformer blocks are imported from `spatial_conformer_db`, which is
itself a frozen upstream reference -- NOT from `dbconformer_blocks`, whose
attention scaling and head count are ours to tune.  Duplicating them a third
time would only risk the two references drifting apart.

Only cfg.n_channels, cfg.n_times and cfg.D are read from the config; every
other hyperparameter is hard-coded to the upstream value so the reference
cannot be tuned by accident.

Input:  (B, C, T)
Output: (B, D)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TBConformerConfig
from .spatial_conformer_db import TransformerEncoderDB

# Upstream constants (DBConformer defaults for BNCI2014001 / BCI-IV-2a).
DB_KERNEL_SIZE = 63
DB_PATCH_SIZE = 125
DB_RADIX = 1        # DBConformer.py:325 passes radix=1 (the Stem default of 2 is unused)
DB_DROPOUT = 0.5
DB_DEPTH = 5

# Upstream's Stem drops the last time point before pooling, guarded by a
# dataset name check: their trials carry an odd sample count (time_sample_num =
# 1001 for BNCI2014001), so the trim is what makes the length divisible by
# patch_size and yields P = 8 patches.  Our trials are already 1000 samples, so
# applying the trim here would leave 999 and silently drop us to P = 7 -- a
# shorter sequence than our own branch sees, which would confound the ablation.
# The trim is therefore off; with T = 1000 this reproduces upstream's P = 8.
DB_TRIM_LAST = False


def _init_weights(m: nn.Module) -> None:
    """DBConformer.py:163 — trunc_normal_(std=0.01), applied to the Stem only."""
    if isinstance(m, nn.Linear):
        torch.nn.init.trunc_normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
        torch.nn.init.trunc_normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class ConvDB(nn.Module):
    """DBConformer.py:120 — Conv1d + optional BN + optional activation."""

    def __init__(self, conv: nn.Conv1d, activation=None, bn: nn.BatchNorm1d = None):
        super().__init__()
        self.conv = conv
        self.activation = activation
        if bn is not None:
            self.conv.bias = None       # BN absorbs the bias
        self.bn = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class InterFreDB(nn.Module):
    """DBConformer.py:138 — sum the radix branches, then GELU."""

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        return F.gelu(sum(x))


class StemDB(nn.Module):
    """DBConformer.py:150 — pointwise spatial mix, depthwise temporal filters,
    InterFre, average pooling into patches, dropout.

    (B, C, T) -> (B, D, P)

    Identical in structure to `temporal_conformer.Stem`; kept here so the
    reference branch stands on its own.
    """

    def __init__(self, in_planes: int, out_planes: int = 40,
                 kernel_size: int = DB_KERNEL_SIZE,
                 patch_size: int = DB_PATCH_SIZE,
                 radix: int = DB_RADIX):
        super().__init__()
        self.out_planes = out_planes
        self.radix = radix
        mid_planes = out_planes * radix

        self.sconv = ConvDB(
            nn.Conv1d(in_planes, mid_planes, 1, bias=False, groups=radix),
            bn=nn.BatchNorm1d(mid_planes), activation=None,
        )

        self.tconv = nn.ModuleList()
        k = kernel_size
        for _ in range(radix):
            self.tconv.append(ConvDB(
                nn.Conv1d(out_planes, out_planes, k, 1, groups=out_planes,
                          padding=k // 2, bias=False),
                bn=nn.BatchNorm1d(out_planes), activation=None,
            ))
            k //= 2

        self.interFre = InterFreDB()
        self.downSampling = nn.AvgPool1d(patch_size, patch_size)
        self.dp = nn.Dropout(DB_DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.sconv(x)                                     # (B, D*radix, T)
        out = torch.split(out, self.out_planes, dim=1)
        out = [m(xi) for xi, m in zip(out, self.tconv)]
        out = self.interFre(out)                                # (B, D, T)
        if DB_TRIM_LAST:
            out = out[:, :, :-1]
        out = self.downSampling(out)                            # (B, D, P)
        out = self.dp(out)
        return out


class PatchEmbeddingTemporalDB(nn.Module):
    """DBConformer.py:150 — Stem + permute to a token sequence.

    (B, C, T) -> (B, P, D)
    """

    def __init__(self, in_planes: int, out_planes: int,
                 kernel_size: int = DB_KERNEL_SIZE,
                 radix: int = DB_RADIX,
                 patch_size: int = DB_PATCH_SIZE):
        super().__init__()
        self.stem = StemDB(
            in_planes=in_planes * radix,
            out_planes=out_planes,
            kernel_size=kernel_size,
            patch_size=patch_size,
            radix=radix,
        )
        # Upstream scopes .apply to this module, so only the Stem is touched.
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)                  # (B, D, P)
        return out.permute(0, 2, 1)         # (B, P, D)


class TemporalFromDBConformer(nn.Module):
    """DBConformer's T-Conformer, unmodified, as a standalone branch.

    Pipeline:
        PatchEmbeddingTemporalDB(x)          -> (B, P, D)
        + pos_embedding_temporal  randn      -> (B, P, D)
        TransformerEncoderDB(depth=5)        -> (B, P, D)   heads=10, drop=0.5
        mean over the P tokens               -> (B, D)

    The mean pooling matches upstream in every configuration: unlike the
    spatial branch, whose pooling depends on chn_atten_flag, the temporal
    features are always reduced by `x_t.mean(dim=1)`.
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        C, D = cfg.n_channels, cfg.D
        P = (cfg.n_times - int(DB_TRIM_LAST)) // DB_PATCH_SIZE

        self.patch_embed = PatchEmbeddingTemporalDB(in_planes=C, out_planes=D)

        # DBConformer.py:330 — plain randn, i.e. std 1.0.
        self.pos_enc = nn.Parameter(torch.randn(1, P, D))

        self.transformer = TransformerEncoderDB(DB_DEPTH, D)

        # Deliberately NO custom init beyond the Stem's: upstream leaves the
        # transformer on PyTorch defaults.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.patch_embed(x)              # (B, P, D)
        x = x + self.pos_enc
        x = self.transformer(x)              # (B, P, D)
        return x.mean(dim=1)                 # (B, D)
