"""TBConformer — Triple Branch Conformer for MI-EEG classification.

Active branches are controlled via config flags:
    use_temporal_branch / use_spatial_branch / use_freq_branch

All 7 non-empty combinations are valid:

    T only      TBConformer(cfg(T=T, S=F, F=F))
    S only      TBConformer(cfg(T=F, S=T, F=F))
    F only      TBConformer(cfg(T=F, S=F, F=T))
    T+S         TBConformer(cfg(T=T, S=T, F=F))   <- DBConformer-style
    T+F         TBConformer(cfg(T=T, S=F, F=T))
    S+F         TBConformer(cfg(T=F, S=T, F=T))
    T+S+F       TBConformer(cfg(T=T, S=T, F=T))   <- full TBConformer (default)

FusionMLP input dim = n_active_branches * D, so it adapts automatically.
"""

import torch
import torch.nn as nn
from .config import TBConformerConfig
from .temporal_conformer import TemporalConformer
from .temporal_conformer_db import TemporalFromDBConformer
from .spatial_conformer import SpatialConformer
from .spatial_conformer_db import SpatialFromDBConformer
from .frequency_conformer import FrequencyConformer
from .fusion import FusionMLP
from .fusion_concat import ConcatFusion


def build_temporal_branch(cfg: TBConformerConfig) -> nn.Module:
    """Pick the temporal branch implementation (cfg.t_impl).

    "tbconformer" — ours: same Stem as upstream, but attention pooling over the
                    patch tokens, sqrt(d_head) scaling, 5 heads.
    "dbconformer" — verbatim upstream T-Conformer: mean pooling, sqrt(emb_size)
                    scaling, 10 heads, drop_p 0.5, randn pos_enc. No t_* knobs.
    """
    impl = getattr(cfg, "t_impl", "tbconformer")
    if impl == "tbconformer":
        return TemporalConformer(cfg)
    if impl == "dbconformer":
        return TemporalFromDBConformer(cfg)
    raise ValueError(f"Unknown t_impl={impl!r} (expected 'tbconformer' or 'dbconformer')")


def build_spatial_branch(cfg: TBConformerConfig) -> nn.Module:
    """Pick the spatial branch implementation (cfg.s_impl).

    "tbconformer" — ours: BN + log-band-power pooling, sqrt(d_head) scaling,
                    5 heads, dropout 0.25, optional CSP front-end.
    "dbconformer" — verbatim upstream S-Conformer, no s_* knobs, no CSP.
    """
    impl = getattr(cfg, "s_impl", "tbconformer")
    if impl == "tbconformer":
        return SpatialConformer(cfg)
    if impl == "dbconformer":
        if getattr(cfg, "use_csp_filter", False):
            raise ValueError(
                "s_impl='dbconformer' is a verbatim port and has no CSP front-end; "
                "use_csp_filter=True would silently do nothing. Drop --use_csp or "
                "switch back to s_impl='tbconformer'."
            )
        return SpatialFromDBConformer(cfg)
    raise ValueError(f"Unknown s_impl={impl!r} (expected 'tbconformer' or 'dbconformer')")


def build_fusion(cfg: TBConformerConfig) -> nn.Module:
    """Pick the fusion module (cfg.fusion_impl).

    "gated"  — ours: per-branch LayerNorm, optional branch dropout, cross-branch
               gate, then the MLP.
    "concat" — ablation: concatenate the branch embeddings and run the same MLP.
               No normalisation, no gate, no branch dropout.
    """
    impl = getattr(cfg, "fusion_impl", "gated")
    if impl == "gated":
        return FusionMLP(cfg)
    if impl == "concat":
        if getattr(cfg, "branch_dropout", 0.0) > 0:
            raise ValueError(
                "fusion_impl='concat' has no branch dropout; --branch_dropout "
                "would silently do nothing. Drop it or switch back to "
                "fusion_impl='gated'."
            )
        return ConcatFusion(cfg)
    raise ValueError(f"Unknown fusion_impl={impl!r} (expected 'gated' or 'concat')")


class TBConformer(nn.Module):

    def __init__(self, cfg: TBConformerConfig | None = None):
        super().__init__()
        if cfg is None:
            cfg = TBConformerConfig()
        self.cfg = cfg

        # Validate before building
        _ = cfg.n_active_branches   # raises AssertionError if all False

        self.t_con = build_temporal_branch(cfg) if cfg.use_temporal_branch else None
        self.s_con = build_spatial_branch(cfg) if cfg.use_spatial_branch else None
        self.f_con = FrequencyConformer(cfg) if cfg.use_freq_branch      else None
        self.fusion = build_fusion(cfg)

        # Auxiliary per-branch classifiers (deep supervision).  Used ONLY during
        # training: each branch must be independently discriminative rather than
        # relying on the joint MLP to clean it up.  The inference path — and the
        # returned logits — are unchanged, so checkpoints stay compatible in shape
        # except for these extra heads.
        self.aux_loss_weight = getattr(cfg, "aux_loss_weight", 0.0)
        self.aux_heads = (
            nn.ModuleList([nn.Linear(cfg.D, cfg.n_classes)
                           for _ in range(cfg.n_active_branches)])
            if self.aux_loss_weight > 0 else None
        )
        # Populated on each training forward pass; read by the Trainer.
        self.aux_logits: list[torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        if self.t_con is not None: feats.append(self.t_con(x))
        if self.s_con is not None: feats.append(self.s_con(x))
        if self.f_con is not None: feats.append(self.f_con(x))

        # Aux heads see the RAW branch embeddings (before the fusion's LayerNorm),
        # so each branch is supervised on its own output.
        self.aux_logits = (
            [head(f) for head, f in zip(self.aux_heads, feats)]
            if (self.aux_heads is not None and self.training) else None
        )
        return self.fusion(*feats)

    def active_branch_names(self) -> list[str]:
        names = []
        if self.t_con is not None: names.append("temporal")
        if self.s_con is not None: names.append("spatial")
        if self.f_con is not None: names.append("frequency")
        return names

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def branch_parameter_counts(self) -> dict[str, int]:
        counts = {}
        if self.t_con is not None:
            counts["temporal"]  = sum(p.numel() for p in self.t_con.parameters()  if p.requires_grad)
        if self.s_con is not None:
            counts["spatial"]   = sum(p.numel() for p in self.s_con.parameters()  if p.requires_grad)
        if self.f_con is not None:
            counts["frequency"] = sum(p.numel() for p in self.f_con.parameters()  if p.requires_grad)
        counts["fusion"] = sum(p.numel() for p in self.fusion.parameters() if p.requires_grad)
        return counts
