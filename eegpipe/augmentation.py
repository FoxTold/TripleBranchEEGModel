"""EEG augmentation.

OFFLINE (augment.py, applied to the train split only, grows the file):
    zhang_augment       Zhang et al. 2021 noise substitution above `cutoff` Hz
                        (original: 8th-order Butterworth HP @ 100 Hz, broadband)
    segment_recombine   Segmentation & Recombination (EEG-Conformer, Song 2023)

ONLINE (train.py, applied per batch / per sample, nothing written to disk):
    AddGaussianNoise    fresh N(0, std^2) per sample per epoch (--gauss_std)
    mixup               lives in the Trainer (--mixup_alpha)

Function bodies are unchanged from tbconformer/data/augmentation.py.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt


def zhang_noise_share(X: np.ndarray, fs: int = 250, cutoff: float = 100.0,
                      order: int = 8) -> float:
    """Fraction of total signal power carried by the Zhang 'noise' S_n.

    ~0 means the swap is a no-op (e.g. 100 Hz cut-off on 4-40 Hz band-passed
    data) and Zhang degenerates to plain duplication of the training set.
    """
    sos = butter(order, cutoff, btype="high", fs=fs, output="sos")
    S_n = sosfiltfilt(sos, X.astype(np.float64), axis=-1)
    return float((S_n ** 2).sum() / max(float((X.astype(np.float64) ** 2).sum()), 1e-30))


def zhang_augment(X: np.ndarray, y: np.ndarray, factor: int = 5, fs: int = 250,
                  cutoff: float = 100.0, order: int = 8):
    """S_aug(i) = S_0(i) - S_n(i) + S_n(k), k != i; S_n = high-pass(>cutoff).

    Defaults follow the original (Zhang, Kim & Eskandarian 2021, EEG-Inception,
    Sec. 2.2): 8th-order Butterworth high-pass, cut-off 100 Hz, applied to
    BROADBAND data (the paper does no band-pass). The filter is run zero-phase
    (sosfiltfilt); the paper does not say, but S_clean + S_n == S_0 either way.
    On data band-passed below `cutoff` the swapped noise is ~0 — check with
    zhang_noise_share().

    Returns ``factor`` extra copies after the originals:
    [X, copy_1, ..., copy_factor], each copy in the same trial order.
    Uses the GLOBAL numpy RNG (np.random.permutation) — seed it beforehand.
    """
    if factor == 0:
        return X, y
    n = X.shape[0]
    sos = butter(order, cutoff, btype="high", fs=fs, output="sos")
    S_n = sosfiltfilt(sos, X, axis=-1).astype(np.float32)
    S_clean = (X - S_n).astype(np.float32)

    extra_X, extra_y = [], []
    for _ in range(factor):
        perm = np.random.permutation(n)
        for i in range(n):
            if perm[i] == i:
                perm[i] = perm[(i + 1) % n]
                perm[(i + 1) % n] = i
        extra_X.append(S_clean + S_n[perm])
        extra_y.append(y.copy())
    return np.concatenate([X] + extra_X, axis=0), np.concatenate([y] + extra_y, axis=0)


def segment_recombine(X: np.ndarray, y: np.ndarray, factor: int = 3,
                      n_segments: int = 8, seed: int | None = None):
    """Per class, build factor*n_class new trials from time segments of
    random same-class donors. New trials are appended after the originals,
    class by class (np.unique order)."""
    if factor == 0:
        return X, y
    n, C, T = X.shape
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, T, n_segments + 1).astype(int)
    bounds = list(zip(edges[:-1], edges[1:]))

    new_X, new_y = [], []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        if len(pool) == 0:
            continue
        for _ in range(int(len(pool) * factor)):
            sample = np.empty((C, T), dtype=X.dtype)
            for (a, b) in bounds:
                donor = pool[rng.integers(len(pool))]
                sample[:, a:b] = X[donor, :, a:b]
            new_X.append(sample)
            new_y.append(int(c))
    if not new_X:
        return X, y
    X_aug = np.concatenate([X, np.stack(new_X, axis=0)], axis=0).astype(np.float32)
    y_aug = np.concatenate([y, np.array(new_y, dtype=y.dtype)], axis=0)
    return X_aug, y_aug


class AddGaussianNoise:
    """Online per-sample additive Gaussian noise (Dataset transform, train only)."""

    def __init__(self, std: float = 0.01):
        self.std = float(std)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.std <= 0 else x + torch.randn_like(x) * self.std
