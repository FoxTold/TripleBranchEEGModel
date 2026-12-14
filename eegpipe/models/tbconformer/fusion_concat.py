"""Plain concatenation fusion — the simplest thing that could work.

This is the ABLATION REFERENCE for `fusion.FusionMLP`.  It answers the question
the gated module raises but cannot answer on its own: is any of the machinery
around the concatenation actually earning its place?

    FusionMLP      per-branch LayerNorm -> branch dropout -> cross-branch gate
                   -> concat -> MLP -> logits
    ConcatFusion   concat -> MLP -> logits

The MLP is byte-for-byte the same in both (same widths from cfg.fusion_hidden,
same GELU, same cfg.dropout_fusion), so a run of this module against FusionMLP
isolates exactly three things and nothing else: the normalisation, the gate,
and the branch dropout.  Everything upstream of the fusion is untouched.

What this deliberately does NOT do, and why it might still win:

  * No LayerNorm.  The branches do settle at different magnitudes, so the first
    Linear does see the largest one loudest.  But a Linear layer can rescale its
    own input columns, and it has 120 of them to do it with; the normalisation
    may simply be doing work the MLP would have done anyway.
  * No gate.  The gate is a per-trial reweighting, and with ~240 training trials
    it is a further 363 parameters spent on a decision the MLP already makes
    statically through its weights.
  * No branch dropout.  Requesting it here is refused rather than ignored.

Input:  1-3 tensors of shape (B, D), one per active branch
Output: (B, n_classes)
"""

import torch
import torch.nn as nn

from .config import TBConformerConfig


class ConcatFusion(nn.Module):
    """Concatenate the branch embeddings and classify. Nothing else."""

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        self.n_branches = cfg.n_active_branches
        self.D = cfg.D
        in_dim = self.n_branches * cfg.D

        layers: list[nn.Module] = []
        prev = in_dim
        for h in cfg.fusion_hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(cfg.dropout_fusion)]
            prev = h
        layers.append(nn.Linear(prev, cfg.n_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, *feats: torch.Tensor) -> torch.Tensor:
        """Args: 1-3 tensors of shape (B, D), one per active branch."""
        return self.net(torch.cat(feats, dim=1))
