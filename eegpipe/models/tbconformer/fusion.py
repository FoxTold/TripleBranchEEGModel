"""Fusion MLP — combines active branch embeddings into class logits.

Input dimension adapts automatically to how many branches are enabled
via cfg.n_active_branches (1, 2 or 3 branches × D).

A cross-branch gate modulates each branch's embedding by a data-dependent
scalar computed from ALL branches together, so the model can down-weight a
branch that is uninformative for a given trial (e.g. lean on the frequency
branch when the temporal one is ambiguous) before the MLP mixes them.  With a
single active branch the gate is a learned scalar and reduces to the old path.
"""

import torch
import torch.nn as nn
from .config import TBConformerConfig


class FusionMLP(nn.Module):
    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        self.n_branches = cfg.n_active_branches
        self.D = cfg.D
        in_dim  = self.n_branches * cfg.D
        hidden  = cfg.fusion_hidden
        dropout = cfg.dropout_fusion

        # Per-branch LayerNorm before concatenation: branch embeddings come out
        # at very different scales (e.g. spatial ~13x larger L2 norm than
        # temporal), so raw concatenation lets the largest branch dominate the
        # gate and the first Linear, muting the others. Normalising each branch
        # to a common scale first makes the gate weight branches by information,
        # not by magnitude; the learnable affine still lets the model re-learn
        # relative importance (init gamma=1, beta=0 -> all branches equal).
        self.branch_norms = nn.ModuleList(
            [nn.LayerNorm(cfg.D) for _ in range(self.n_branches)]
        )

        # Branch dropout: zero whole branches at random during training so the
        # fusion cannot co-adapt to a single dominant branch (here: temporal).
        self.branch_dropout = getattr(cfg, "branch_dropout", 0.0)

        # Cross-branch gate: one scalar per branch from the concatenated context.
        self.gate = nn.Linear(in_dim, self.n_branches)

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, cfg.n_classes))

        self.net = nn.Sequential(*layers)

    def _drop_branches(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """Per-sample branch dropout with inverted scaling.

        Drops each branch independently for each sample, guaranteeing at least one
        survives (a sample with every branch zeroed carries no signal at all).
        Scaling by 1/(1-p) keeps the expected magnitude entering the MLP matched
        between training and inference, as in standard inverted dropout.
        """
        p = self.branch_dropout
        B, dev = feats[0].shape[0], feats[0].device
        keep = torch.rand(B, self.n_branches, device=dev) >= p     # (B, n)

        empty = ~keep.any(dim=1)
        if empty.any():                                            # rescue: keep one
            rescue = torch.randint(0, self.n_branches, (int(empty.sum()),), device=dev)
            keep[empty, rescue] = True

        scale = 1.0 / (1.0 - p)
        return [f * keep[:, i:i + 1].to(f.dtype) * scale for i, f in enumerate(feats)]

    def forward(self, *feats: torch.Tensor) -> torch.Tensor:
        """Args: 1–3 tensors of shape (B, D), one per active branch."""
        feats = [norm(f) for norm, f in zip(self.branch_norms, feats)]  # common scale
        if self.training and self.branch_dropout > 0 and self.n_branches > 1:
            feats = self._drop_branches(feats)           # whole branches → 0
        ctx = torch.cat(feats, dim=1)                    # (B, n_branches*D)
        gates = torch.sigmoid(self.gate(ctx))            # (B, n_branches)
        gated = [f * gates[:, i:i + 1] for i, f in enumerate(feats)]
        return self.net(torch.cat(gated, dim=1))
