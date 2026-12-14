"""Frequency Conformer branch (F-Con) — STFT + 2D-CNN + frequency-band transformer.

The STFT produces a spectrogram: a (frequency × time) map whose bands carry
their *temporal* power trajectory — WHEN a band's power drops (ERD) or rebounds
(ERS), the defining signature of motor imagery.

Design notes:
  * The head is a plain CNN by default.  Self-attention was tried twice and lost
    twice.  First as a transformer over raw frequency patches (113k params):
    it memorised session T and tested at chance.  Then, properly, as a Conformer
    head on top of this CNN (tokens = frequency bands, shallow transformer,
    attention pool) — measured ~5-6 pp WORSE than the CNN head on S2, and the
    gap held across depth 1 and 2 and across 8, 16 and 20 tokens.  So it is
    neither a capacity nor a token-count problem: attention over frequency-band
    tokens does not pay off at ~200 trials, where the convolutional locality
    prior wins outright.
  * The Conformer head remains available (cfg.f_use_transformer=True) because it
    is a documented ablation.  When enabled: CNN → f_n_tokens frequency-band
    tokens → Linear(c2, D) + pos_enc → TransformerEncoder → attention pool.  The
    idea is sound on paper — it completes the branch triad (T-Con attends over
    time patches, S-Con over channels, F-Con over frequency bands) and gives
    attention a physiological job (mu<->beta cross-frequency coupling, the
    motivation behind architectures such as IFNet) — it just does not survive
    contact with this data.
  * The spatial filter is kept LINEAR (no GELU): a nonlinearity on the time
    signal before the STFT half-wave-rectifies it and injects harmonics/DC that
    corrupt the very spectrum this branch is meant to read.
  * Spectrogram normalisation is per-SAMPLE (InstanceNorm2d, no batch running
    stats), so eval does not depend on training-set statistics — robust to the
    session T→E power shift that is the core challenge of BCI-IV-2a.

Dimension trace (defaults: C=22, T=1000, fs=250, n_fft=250, hop=50,
                 f_min=4 Hz, n_spatial=4, D=40, n_tokens=8):
    (B, C, T)
    → SpatialFilter  Conv1d(C, 4, k=1) + BN     (B, 4, 1000)   [LINEAR]
    → STFT(n_fft=250, hop=50) → |.| → log1p      (B, 4, 126, 21)
    → select freq bins [4 : 44]                  (B, 4, 40, 21)   [4–43 Hz]
    → InstanceNorm2d (per sample, per channel)   (B, 4, 40, 21)
    → Conv2d(4→16) BN GELU → MaxPool2d(2)        (B, 16, 20, 10)
    → Conv2d(16→32) BN GELU                      (B, 32, 20, 10)
    → AdaptiveAvgPool2d((8, 1))  [pool TIME]     (B, 32, 8, 1)
    → Flatten → Dropout → Linear(256, D)         (B, 40)          [default head]

  with cfg.f_use_transformer=True the last line is replaced by:
    → tokenise: squeeze + permute                (B, 8, 32)     [8 band tokens]
    → Linear(32 → D) + pos_enc                   (B, 8, 40)
    → TransformerEncoder(depth=2, heads=2)       (B, 8, 40)
    → FreqBandAttentionPool                      (B, 40)

Input:  (B, C, T)
Output: (B, D)
"""

import torch
import torch.nn as nn
from .config import TBConformerConfig
from .dbconformer_blocks import TransformerEncoder


class SpatialFilter(nn.Module):
    """Learnable LINEAR spatial combination of C channels → n_spatial virtual
    channels (CSP-like). No activation: it runs *before* the STFT, where a
    nonlinearity would distort the spectrum with rectification harmonics."""

    def __init__(self, n_channels: int, n_spatial: int):
        super().__init__()
        self.conv = nn.Conv1d(n_channels, n_spatial, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(n_spatial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))          # affine (linear per sample)


class STFTSpectrogram(nn.Module):
    """STFT → log-magnitude spectrogram → select MI band → per-sample norm.

    Returns a (B, n_spatial, n_sel, n_frames) spectrogram tensor ready for the
    2D-CNN. InstanceNorm2d normalises each spatial channel's (freq × time) map
    independently per trial (track_running_stats=False), so there is no
    train/eval discrepancy and no dependence on session-T batch statistics.
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        self.n_fft   = cfg.f_stft_n_fft
        self.hop     = cfg.f_stft_hop
        self.bin_low = cfg.f_bin_low
        self.n_sel   = cfg.f_n_sel

        # Hann window registered as buffer so it follows .to(device)
        self.register_buffer("window", torch.hann_window(self.n_fft))

        # Per-sample, per-channel normalisation of the (freq × time) map.
        self.norm = nn.InstanceNorm2d(cfg.f_n_spatial, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_spatial, T)
        B, S, T = x.shape

        xf = x.reshape(B * S, T)
        spec = torch.stft(
            xf, n_fft=self.n_fft, hop_length=self.hop,
            win_length=self.n_fft, window=self.window,
            center=True, return_complex=True,
        )                                    # (B*S, F, frames) complex
        mag = torch.log1p(spec.abs())        # (B*S, F, frames)

        F_bins, frames = mag.shape[-2], mag.shape[-1]
        mag = mag.reshape(B, S, F_bins, frames)

        # Select MI-relevant frequency range (bin index = Hz at 1 Hz/bin)
        mag = mag[:, :, self.bin_low:self.bin_low + self.n_sel, :]   # (B, S, n_sel, frames)

        return self.norm(mag)                # (B, S, n_sel, frames)


class FreqBandAttentionPool(nn.Module):
    """Softmax-weighted sum over the frequency-band tokens → (B, D).

    Mirrors the attention pooling of the temporal and spatial branches.  The
    weights are interpretable: they show which bands (mu vs beta) the model
    relies on for a given trial.

    (B, N, D) → scores (B, N, 1) → softmax over N → weighted sum → (B, D)
    """

    def __init__(self, emb_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.Tanh(),
            nn.Linear(emb_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(x), dim=1)   # (B, N, 1)
        return (weights * x).sum(dim=1)                # (B, D)


class FrequencyConformer(nn.Module):
    """Frequency branch: linear spatial filter → STFT → 2D-CNN → transformer.

    The CNN supplies the locality/weight-sharing prior that makes this branch
    trainable on tiny EEG datasets; the shallow transformer on top relates the
    resulting frequency-band tokens to one another.
    """

    def __init__(self, cfg: TBConformerConfig):
        super().__init__()
        c1, c2 = 16, 32
        self.n_tokens       = cfg.f_n_tokens
        self.use_transformer = getattr(cfg, "f_use_transformer", True)

        self.spatial_filter = SpatialFilter(cfg.n_channels, cfg.f_n_spatial)
        self.spectrogram    = STFTSpectrogram(cfg)

        self.cnn = nn.Sequential(
            nn.Conv2d(cfg.f_n_spatial, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(cfg.f_dropout),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2), nn.GELU(),
            # Pool the TIME axis to 1 but KEEP frequency positions: MI is defined
            # by *which* band (mu vs beta) desynchronises, so a global pool over
            # frequency (translation-invariant) would discard the key axis.
            # The surviving f_n_tokens positions become the transformer's tokens.
            nn.AdaptiveAvgPool2d((self.n_tokens, 1)),   # (B, c2, n_tokens, 1)
        )

        if self.use_transformer:
            # Each frequency band becomes a token of width D.
            self.token_proj = nn.Linear(c2, cfg.D)
            self.pos_enc = nn.Parameter(torch.zeros(1, self.n_tokens, cfg.D))
            torch.nn.init.trunc_normal_(self.pos_enc, std=cfg.f_pos_std)
            self.transformer = TransformerEncoder(
                depth=cfg.f_depth,
                emb_size=cfg.D,
                num_heads=cfg.f_heads,
                drop_p=cfg.f_dropout,
            )
            self.attn_pool = FreqBandAttentionPool(cfg.D)
        else:
            # CNN-only head (previous behaviour), kept for A/B comparison.
            self.proj = nn.Sequential(
                nn.Flatten(),                     # (B, c2 * n_tokens)
                nn.Dropout(cfg.f_dropout),
                nn.Linear(c2 * self.n_tokens, cfg.D),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = self.spatial_filter(x)    # (B, n_spatial, T)          [linear]
        x = self.spectrogram(x)       # (B, n_spatial, n_sel, frames)
        x = self.cnn(x)               # (B, c2, n_tokens, 1)

        if not self.use_transformer:
            return self.proj(x)       # (B, D)

        x = x.squeeze(-1).permute(0, 2, 1)   # (B, n_tokens, c2)   band tokens
        x = self.token_proj(x)               # (B, n_tokens, D)
        x = x + self.pos_enc
        x = self.transformer(x)              # (B, n_tokens, D)
        return self.attn_pool(x)             # (B, D)
