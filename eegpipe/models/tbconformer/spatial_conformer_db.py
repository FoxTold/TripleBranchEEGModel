"""Faithful port of DBConformer's spatial branch (S-Conformer).

This is the ABLATION REFERENCE for `spatial_conformer.SpatialConformer`, which
started as a port of the same branch but has since drifted.  Everything here is
a line-for-line transcription of `models/DBConformer.py` from
https://github.com/wzwvv/DBConformer (commit state as of 2026-08), assembled
into a self-contained branch module with the same (B, C, T) -> (B, D) interface
as the rest of this repo.

The blocks are DUPLICATED here rather than imported from `dbconformer_blocks`
on purpose: this file is a frozen reference, so tuning the shared blocks (which
the temporal branch uses) must not silently change what "the original" means.

Where the original lives, for verification:

    PatchEmbeddingSpatial          DBConformer.py:175-192
    MultiHeadAttention             DBConformer.py:194-220
    TransformerEncoder(Block)      DBConformer.py:250-274
    pos_embedding_spatial          DBConformer.py:331   randn(1, C, D)
    spatial_transformer            DBConformer.py:334   TransformerEncoder(5, 40)
    spatial_attn_pool              DBConformer.py:343-347
    attention pooling forward      DBConformer.py:376-379

Differences from `SpatialConformer` (i.e. what this ablation tests):

    1. Patch embedding pooling.  Original: ELU -> AdaptiveAvgPool1d(1) ->
       Flatten -> Linear(spa_dim, D).  Ours adds BatchNorm1d before the ELU and
       pools [mean ; log-variance], i.e. log band-power, doubling the projection
       input to 2*spa_dim.
    2. Attention scaling.  Original divides the energy by sqrt(emb_size)
       (sqrt(40) ~ 6.32); ours divides by sqrt(d_head) (sqrt(8) ~ 2.83).
    3. Heads / dropout.  The original's TransformerEncoder never forwards
       num_heads or drop_p, so the spatial transformer is always heads=10,
       drop_p=0.5.  Ours uses cfg.s_heads=5, cfg.s_dropout=0.25.
    4. Positional encoding init.  Original: randn -> std 1.0.  Ours:
       trunc_normal_(std=cfg.s_pos_std=0.5).
    5. Weight init.  The original applies none (PyTorch defaults).  Ours applies
       trunc_normal_ to every Linear/Conv1d, including Q/K/V.
    6. No CSP front-end here -- that is our addition, absent upstream.

Only cfg.n_channels, cfg.n_times and cfg.D are read from the config; every other
hyperparameter is hard-coded to the upstream value so the reference cannot be
tuned by accident.

Input:  (B, C, T)
Output: (B, D)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TBConformerConfig

# Upstream constants (DBConformer defaults; args.spa_dim=16, chn_depth=5).
DB_SPA_DIM = 16
DB_SPA_KERNEL = 25
DB_SPA_STRIDE = 5
DB_DEPTH = 5
DB_HEADS = 10
DB_DROP_P = 0.5
DB_FFN_EXPANSION = 4


class PatchEmbeddingSpatialDB(nn.Module):
    """DBConformer.py:175 — per-electrode CNN, average-pooled to one vector.

    (B, C, T) -> (B*C, 1, T) -> Conv1d -> ELU -> AdaptiveAvgPool1d(1)
              -> Flatten -> Linear(spa_dim, D) -> (B, C, D)

    Note there is no normalisation and no band-power term: the whole trial
    collapses to the temporal MEAN of a rectified-ish (ELU) activation.
    """

    def __init__(self, spa_dim: int = DB_SPA_DIM, emb_size: int = 40):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, spa_dim, kernel_size=DB_SPA_KERNEL, stride=DB_SPA_STRIDE,
                      padding=DB_SPA_KERNEL // 2),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(spa_dim, emb_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        x = x.reshape(B * C, 1, T)
        x = self.encoder(x)               # (B*C, D)
        return x.view(B, C, -1)           # (B, C, D)


class MultiHeadAttentionDB(nn.Module):
    """DBConformer.py:194 — scaling is sqrt(emb_size), NOT sqrt(head_dim).

    The einops rearrange calls are replaced by view/transpose, which is exactly
    equivalent for the "b n (h d) -> b h n d" pattern.
    """

    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        assert emb_size % num_heads == 0, \
            f"emb_size={emb_size} must be divisible by num_heads={num_heads}"
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_head = emb_size // num_heads

        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.d_head

        Q = self.queries(x).view(B, N, H, Dh).transpose(1, 2)
        K = self.keys(x).view(B, N, H, Dh).transpose(1, 2)
        V = self.values(x).view(B, N, H, Dh).transpose(1, 2)

        energy = torch.einsum('bhqd, bhkd -> bhqk', Q, K)
        if mask is not None:
            energy = energy.masked_fill(~mask, torch.finfo(torch.float32).min)

        scaling = self.emb_size ** 0.5        # upstream: emb_size, not d_head
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)

        out = torch.einsum('bhqk, bhkd -> bhqd', att, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.projection(out)


class ResidualAddDB(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # Upstream writes `x = self.fn(x); x += res`. Out-of-place here: same
        # value, same gradient, no autograd hazard.
        return x + self.fn(x, **kwargs)


class FeedForwardBlockDB(nn.Sequential):
    def __init__(self, emb_size: int, expansion: int, drop_p: float):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlockDB(nn.Sequential):
    """DBConformer.py:250 — Pre-LN block, upstream defaults baked in."""

    def __init__(self, emb_size: int, num_heads: int = DB_HEADS,
                 drop_p: float = DB_DROP_P,
                 forward_expansion: int = DB_FFN_EXPANSION,
                 forward_drop_p: float = DB_DROP_P):
        super().__init__(
            ResidualAddDB(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttentionDB(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAddDB(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlockDB(emb_size, expansion=forward_expansion,
                                   drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
        )


class TransformerEncoderDB(nn.Sequential):
    """DBConformer.py:272 — note the signature: num_heads/drop_p are NOT
    forwarded upstream, so every stack runs at heads=10, drop_p=0.5."""

    def __init__(self, depth: int, emb_size: int):
        super().__init__(*[TransformerEncoderBlockDB(emb_size) for _ in range(depth)])


class SpatialFromDBConformer(nn.Module):
    """DBConformer's S-Conformer, unmodified, as a standalone branch.

    Pipeline:
        PatchEmbeddingSpatialDB(x)          -> (B, C, D)
        + pos_embedding_spatial  randn      -> (B, C, D)
        TransformerEncoderDB(depth=5)       -> (B, C, D)   heads=10, drop=0.5
        spatial_attn_pool  (softmax over C) -> (B, D)

    The pooling matches upstream's DEFAULT configuration (branch='all',
    gate_flag=False, chn_atten_flag=True), which is the one the paper reports.
    Upstream's `branch='spatial'` path mean-pools instead and is annotated
    "Using S-Conformer-only doesn't work"; the attention pool is the fair
    comparison against our branch, which also attention-pools.
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        C, D = cfg.n_channels, cfg.D

        self.patch_embed = PatchEmbeddingSpatialDB(spa_dim=DB_SPA_DIM, emb_size=D)

        # DBConformer.py:331 — plain randn, i.e. std 1.0.
        self.pos_enc = nn.Parameter(torch.randn(1, C, D))

        self.transformer = TransformerEncoderDB(DB_DEPTH, D)

        # DBConformer.py:343 — spatial_attn_pool.
        self.attn_pool = nn.Sequential(
            nn.Linear(D, D),
            nn.Tanh(),
            nn.Linear(D, 1),
        )

        # Deliberately NO custom weight init: upstream relies on PyTorch defaults.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.patch_embed(x)                      # (B, C, D)
        x = x + self.pos_enc
        x = self.transformer(x)                      # (B, C, D)

        scores = self.attn_pool(x)                   # (B, C, 1)
        weights = torch.softmax(scores, dim=1)       # (B, C, 1)
        return torch.sum(weights * x, dim=1)         # (B, D)
