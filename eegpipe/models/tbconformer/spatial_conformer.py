"""Spatial Conformer branch (S-Con) — DBConformer-derived, NOT identical.

Derived from DBConformer's PatchEmbeddingSpatial + TransformerEncoder, with
four deliberate changes.  The verbatim upstream branch lives in
`spatial_conformer_db.SpatialFromDBConformer`; select between them with
cfg.s_impl ("tbconformer" | "dbconformer").

    PatchEmbeddingSpatial:
        (B, C, T)
        -> reshape  (B*C, 1, T)
        -> Conv1d(1, spa_dim, kernel=25, stride=5, pad=12)
        -> BatchNorm1d + ELU                    [ADDED: upstream has no norm]
        -> [mean ; log-var] pool                [ADDED: upstream avg-pools only]
        -> Linear(2*spa_dim, D)                 [upstream: Linear(spa_dim, D)]
        -> reshape  (B, C, D)

    SpatialTransformerEncoder:  depth=5, heads=cfg.s_heads=5, drop=cfg.s_dropout
        (upstream is hard-wired to heads=10, drop_p=0.5, and scales attention by
         sqrt(emb_size) where the shared block here scales by sqrt(d_head))
        (B, C, D) + pos_enc(std=cfg.s_pos_std) -> Transformer -> (B, C, D)
        (upstream pos_enc is randn, i.e. std 1.0)

    ChannelAttentionPool  (DBConformer's spatial_attn_pool, unchanged):
        Linear(D, D) -> Tanh -> Linear(D, 1)
        -> softmax over C channels
        -> weighted sum  -> (B, D)

Also unlike upstream: every Linear/Conv1d gets a trunc_normal_ init, and an
optional CSP-like linear front-end (cfg.use_csp_filter) can precede the
embedding.

Input:  (B, C, T)
Output: (B, D)

Reference: https://github.com/wzwvv/DBConformer
"""

import torch
import torch.nn as nn
from .config import TBConformerConfig
from .dbconformer_blocks import TransformerEncoder


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        # std=0.02 (standard transformer init); 0.01 started Q/K/V near zero.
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


class CSPSpatialFilter(nn.Module):
    """Learnable LINEAR cross-channel spatial filter (CSP / FBCSP-like).

    Conv1d(C -> C', kernel=1) with NO activation: mixes the C electrodes into C'
    virtual channels via learned linear combinations. This is the inductive bias
    the per-channel embedding lacks — the attention pool is a convex combination
    over channel tokens, so it can focus on a channel but cannot form the
    C3-minus-C4 contrast that separates left/right-hand MI. Kept linear (like the
    frequency branch's front-end) so it stays a true spatial filter; BN then
    standardises each virtual channel.
    """

    def __init__(self, n_channels: int, n_virtual: int):
        super().__init__()
        self.conv = nn.Conv1d(n_channels, n_virtual, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(n_virtual)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, C', T)
        return self.bn(self.conv(x))


class PatchEmbeddingSpatial(nn.Module):
    """Spatial patch embedding with band-power pooling.

    Treats each electrode as an independent 1D time series and applies the same
    small CNN to every channel.  Unlike DBConformer's original (which only
    average-pools the rectified activation and discards the band power that
    distinguishes MI classes), this version pools BOTH the temporal mean AND the
    log-variance of each conv feature.  log-variance == log band-power, the
    classic CSP/FBCSP discriminative feature for motor imagery — without it the
    branch collapses to chance when used on its own.

    (B, C, T) → (B*C, 1, T) → Conv1d → BN → ELU
              → [mean ; log-var] pool → Linear(2*spa_dim, D) → (B, C, D)
    """

    def __init__(self, spa_dim: int, kernel: int, stride: int, emb_size: int):
        super().__init__()
        self.conv = nn.Conv1d(1, spa_dim, kernel_size=kernel, stride=stride,
                              padding=kernel // 2)
        # #2: normalize conv features per filter (DBConformer's temporal Stem
        # uses BatchNorm everywhere; the spatial embedding had none).
        self.bn  = nn.BatchNorm1d(spa_dim)
        self.act = nn.ELU()
        # #1: mean + log-variance → 2*spa_dim features feed the projection.
        self.proj = nn.Linear(2 * spa_dim, emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        x = x.reshape(B * C, 1, T)        # (B*C, 1, T)
        x = self.act(self.bn(self.conv(x)))  # (B*C, spa_dim, T')

        mean = x.mean(dim=-1)                          # (B*C, spa_dim)
        var  = x.var(dim=-1, unbiased=False)           # (B*C, spa_dim)
        logvar = torch.log(var + 1e-6)                 # log band-power
        feat = torch.cat([mean, logvar], dim=-1)       # (B*C, 2*spa_dim)

        x = self.proj(feat)               # (B*C, D)
        return x.view(B, C, -1)           # (B, C, D)


class ChannelAttentionPool(nn.Module):
    """DBConformer spatial_attn_pool: softmax-weighted sum over electrode tokens.

    Learns which electrodes are most informative for the current MI class.
    The weights are interpretable: highest values over contralateral motor cortex
    (C3/C4) during left/right hand MI.

    (B, C, D) → scores (B, C, 1) → softmax → weighted sum → (B, D)
    """

    def __init__(self, emb_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.Tanh(),
            nn.Linear(emb_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D)
        scores  = self.attn(x)                     # (B, C, 1)
        weights = torch.softmax(scores, dim=1)     # (B, C, 1)
        return (weights * x).sum(dim=1)            # (B, D)


class SpatialConformer(nn.Module):
    """Spatial Conformer — DBConformer-derived spatial branch (see module docstring).

    Pipeline:
        PatchEmbeddingSpatial(x) → (B, C, D)
        + pos_enc
        TransformerEncoder       → (B, C, D)   [depth=5, heads=cfg.s_heads]
        ChannelAttentionPool     → (B, D)
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        C, D = cfg.n_channels, cfg.D

        # Optional CSP-like front-end: linear cross-channel mixing into C'
        # virtual channels. When on, the transformer's tokens become virtual
        # channels (CSP combos) instead of raw electrodes. Off -> unchanged.
        self.csp = CSPSpatialFilter(C, cfg.s_csp_dim) if getattr(cfg, "use_csp_filter", False) else None
        n_tokens = cfg.s_csp_dim if self.csp is not None else C

        self.patch_embed = PatchEmbeddingSpatial(
            spa_dim=cfg.s_spa_dim,
            kernel=cfg.s_spa_kernel,
            stride=cfg.s_spa_stride,
            emb_size=D,
        )

        # #3: strong pos_enc init so each channel token carries a distinct
        # identity.  In the spatial branch, channel position IS the
        # discriminative signal (C3 vs C4 for left/right MI); the old std=0.02
        # left all 22 tokens near-identical, collapsing Left/Right.
        self.pos_enc = nn.Parameter(torch.zeros(1, n_tokens, D))
        torch.nn.init.trunc_normal_(self.pos_enc, std=cfg.s_pos_std)

        # #4: lower dropout than the shared 0.5 — with only 22 channel tokens,
        # 0.5 over 5 layers is too aggressive for this branch to converge.
        self.transformer = TransformerEncoder(
            depth=cfg.s_depth,
            emb_size=D,
            num_heads=cfg.s_heads,
            drop_p=cfg.s_dropout,
        )

        self.attn_pool = ChannelAttentionPool(D)

        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        if self.csp is not None:
            x = self.csp(x)           # (B, C', T)  linear cross-channel mix
        x = self.patch_embed(x)       # (B, C'|C, D)
        x = x + self.pos_enc
        x = self.transformer(x)       # (B, C'|C, D)
        return self.attn_pool(x)      # (B, D)
