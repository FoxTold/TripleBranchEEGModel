from dataclasses import dataclass, field
from typing import List


@dataclass
class TBConformerConfig:
    # ── Data ──────────────────────────────────────────────────────────────
    n_channels: int = 22        # EEG electrodes (BCI-IV-2a)
    n_times: int = 1000         # samples per trial (4 s × 250 Hz)
    n_classes: int = 4          # 4=L/R/Feet/Tongue  3=L/R/Feet  2=L/R
    fs: int = 250               # sampling frequency (Hz)

    # ── Shared embedding dimension ────────────────────────────────────────
    D: int = 40                 # embedding dimension (all branches)

    # ── Temporal Conformer — DBConformer-derived Stem ─────────────────────
    # Stem: pointwise mix → depthwise temporal conv → AvgPool
    # NOTE: the Stem is identical to DBConformer, but the branch is not: ours
    # replaces upstream's uniform mean over patch tokens with attention pooling,
    # and uses sqrt(d_head) attention scaling with 5 heads instead of
    # sqrt(emb_size) with 10. Set t_impl="dbconformer" to build the verbatim
    # upstream branch instead (models/temporal_conformer_db.py), which ignores
    # every t_* knob below — that is the point of the ablation.
    t_impl: str = "tbconformer"  # "tbconformer" (ours) | "dbconformer" (verbatim port)
    t_patch_size: int = 125     # AvgPool window → P_t = n_times / t_patch_size = 8
    t_kernel_size: int = 63     # depthwise temporal conv kernel (padding = k//2)
    t_radix: int = 1            # parallel temporal scales (DBConformer default = 1)
    t_dropout: float = 0.5      # Stem dropout
    t_depth: int = 5            # Transformer depth  (DBConformer default; optimal for all_subjects)
    t_heads: int = 5            # Attention heads  (D // t_heads = 8 per head; 10 heads gave tiny 4-dim heads)

    # ── Spatial Conformer — DBConformer-derived PatchEmbeddingSpatial ─────
    # Per-channel Conv1d → BN → ELU → [mean ; log-var] → Linear → (B, C, D)
    # NOTE: not identical to DBConformer. Ours adds BatchNorm and a log-variance
    # (band-power) pooling term, uses sqrt(d_head) attention scaling, 5 heads,
    # dropout 0.25 and pos_enc std 0.5. Set s_impl="dbconformer" to build the
    # verbatim upstream branch instead (models/spatial_conformer_db.py), which
    # ignores every s_* knob below — that is the point of the ablation.
    s_impl: str = "tbconformer"  # "tbconformer" (ours) | "dbconformer" (verbatim port)
    s_spa_dim: int = 16         # channel conv output dimension
    s_spa_kernel: int = 25      # per-channel Conv1d kernel
    s_spa_stride: int = 5       # per-channel Conv1d stride
    s_depth: int = 5            # Transformer depth  (DBConformer default)
    s_heads: int = 5            # Attention heads  (D // s_heads = 8 per head; 10 heads gave tiny 4-dim heads)
    s_pos_std: float = 0.5      # pos_enc init std — channel identity (DBConformer randn~1.0)
    s_dropout: float = 0.25     # spatial transformer dropout (lower than 0.5: only 22 tokens)
    # Optional CSP-like front-end: a linear cross-channel filter (Conv1d k=1)
    # mixing the C electrodes into s_csp_dim virtual channels BEFORE the
    # per-channel band-power embedding — the FBCSP inductive bias the branch
    # otherwise lacks. Transformer + attention pool stay. Off by default.
    use_csp_filter: bool = False
    s_csp_dim: int = 22         # virtual channels produced by the CSP filter

    # ── Frequency Conformer — STFT-based time-frequency branch (novel) ────
    # STFT replaces single-window FFT: captures WHEN each band's power changes
    # (ERD/ERS dynamics), not just the average spectrum over the whole trial.
    f_n_spatial: int = 4        # spatial filters before STFT
    f_min_hz: float = 4.0       # low cut (Hz) — start at 4 Hz so all freq tokens
                                #   land on MI-relevant mu/beta bands. 0.5 wasted
                                #   the first ~4 tokens on sub-4 Hz content that the
                                #   4-40 bandpass already attenuates.
    f_max_hz: float = 40.0      # high cut (Hz) — bandpass is 4-40, so 40 covers MI
    f_stft_n_fft: int = 250     # STFT window → fs/n_fft = 1 Hz/bin, 126 freq bins
    f_stft_hop: int = 50        # hop → n_times/hop + 1 = 21 time frames
    f_n_patches: int = 20       # frequency-band tokens
    f_patch_size: int = 2       # bins per patch (2 Hz each) → 20 × 2 = 40 bins
    # Conformer head: the CNN turns the spectrogram into f_n_tokens frequency-band
    # tokens, then a transformer models the relations BETWEEN bands (mu<->beta
    # cross-frequency coupling).  This completes the branch triad: T-Con attends
    # over time patches, S-Con over channels, F-Con over frequency bands.
    # OFF by default: measured ~5-6 pp WORSE than the plain CNN head on S2, and the
    # gap held across all four configurations tried (depth 1 and 2; 8, 16 and 20
    # tokens), so it is not a capacity or token-count problem — attention over
    # frequency-band tokens simply does not pay off at ~200 trials.  Kept switchable
    # because it is a documented ablation.
    f_use_transformer: bool = False  # True → conformer head (tokens + transformer)
    f_n_tokens: int = 8         # frequency-band tokens (also the CNN's freq pooling size)
    f_depth: int = 2            # Transformer depth.  2, NOT the 5 used by T/S:
                                #   only 8 tokens and ~200 trials — depth 5 gives 107k
                                #   params, essentially the config of an earlier version
                                #   that memorised session T and tested at chance.
    f_heads: int = 2            # Attention heads  (D // f_heads = 20 per head)
    f_pos_std: float = 0.5      # pos_enc init std — band identity matters (mu vs
                                #   beta), same rationale as the spatial branch
    f_ffn_dim: int = 160        # FFN hidden dim (= D * 4, set by the shared block)
    f_dropout: float = 0.3      # frequency branch dropout (CNN + transformer)

    # ── Shared Transformer settings (T and S branches) ────────────────────
    ffn_expansion: int = 4      # FFN = D * ffn_expansion  (DBConformer: 4)
    dropout_transformer: float = 0.5  # DBConformer default

    # ── Branch toggles ────────────────────────────────────────────────────
    # Set any combination to test individual / paired / full architecture.
    # At least one branch must be True.
    use_temporal_branch: bool = True   # T-Con: temporal patch transformer
    use_spatial_branch:  bool = True    # S-Con: per-electrode transformer
    use_freq_branch:     bool = True    # F-Con: FFT frequency-band transformer

    @property
    def n_active_branches(self) -> int:
        n = int(self.use_temporal_branch) + int(self.use_spatial_branch) + int(self.use_freq_branch)
        assert n >= 1, "At least one branch must be True in TBConformerConfig"
        return n

    # ── Fusion MLP ────────────────────────────────────────────────────────
    # "concat" — DEFAULT: plain concatenation + MLP, nothing else
    #            (models/fusion_concat.py).
    # "gated"  — per-branch LayerNorm + cross-branch gate + the same MLP
    #            (models/fusion.py). Was the default until it was measured
    #            against "concat" and matched it exactly, so its 603 extra
    #            parameters buy nothing. Kept switchable as the ablation, and
    #            it is the only impl that supports branch_dropout.
    fusion_impl: str = "concat"
    fusion_hidden: List[int] = field(default_factory=lambda: [80, 40])
    dropout_fusion: float = 0.5

    # ── Fusion regularisation (both add ZERO inference parameters) ────────
    # Diagnosis they address: on 9 subjects the 3-branch fusion is WORSE than the
    # temporal branch alone for 5/9 subjects.  A working gate could never make
    # things worse — at worst it would zero the weak branch and recover
    # temporal-alone.  So the gate fails at its one job, because (a) sigmoid never
    # reaches 0, (b) the first Linear mixes every branch into every hidden unit
    # regardless of the gate, and (c) the weak branch still receives gradients.
    aux_loss_weight: float = 0.0   # >0 → per-branch auxiliary CE head during
                                   #   training (deep supervision).  Each branch
                                   #   must become independently discriminative
                                   #   instead of leaning on the joint MLP, which
                                   #   is what lets a weak branch act as noise the
                                   #   MLP then overfits to cancel.  Heads are
                                   #   train-only; inference path is unchanged.
    branch_dropout: float = 0.0    # >0 → randomly zero whole branches per sample
                                   #   during training.  Stops the fusion from
                                   #   co-adapting to one branch and forces the
                                   #   gate to mean something.

    # ── Training ──────────────────────────────────────────────────────────
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    n_epochs: int = 500
    early_stop_patience: int = 30
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    # Metric used to pick best.pt and drive early stopping.
    #   "val_kappa" (max) — default, matches the target metric.
    #   "val_loss"  (min) — far smoother when the val set is tiny (e.g. 44
    #                       trials), so best.pt isn't chosen on a noisy kappa.
    monitor_metric: str = "val_kappa"
    lr_patience: int = 25
    lr_factor: float = 0.5
    mixup_alpha: float = 0.4
    zhang_augment_factor: int = 5
    # Zhang noise-substitution cutoff (Hz). 100 Hz = original paper, valid only
    # on broadband data (preprocess.py --no_bandpass). On 4-40 Hz band-passed
    # data it swaps ~0% of the power; the old 30 Hz workaround swaps ~3% but,
    # zero-phase, also ~23% of 28 Hz and ~4% of 25 Hz (high beta).
    zhang_cutoff: float = 100.0

    # ── Derived helpers ───────────────────────────────────────────────────
    @property
    def t_n_patches(self) -> int:
        return self.n_times // self.t_patch_size      # 1000 // 125 = 8

    @property
    def f_stft_n_freqs(self) -> int:
        return self.f_stft_n_fft // 2 + 1             # 250 // 2 + 1 = 126

    @property
    def f_stft_n_frames(self) -> int:
        # torch.stft(center=True): n_frames = n_times // hop + 1
        return self.n_times // self.f_stft_hop + 1    # 1000 // 50 + 1 = 21

    @property
    def f_n_bins(self) -> int:
        # alias used by shape tests — number of available STFT freq bins
        return self.f_stft_n_freqs

    @property
    def f_bin_low(self) -> int:
        return round(self.f_min_hz * self.f_stft_n_fft / self.fs)   # ~0

    @property
    def f_n_sel(self) -> int:
        return self.f_n_patches * self.f_patch_size   # 20 × 2 = 40 bins
