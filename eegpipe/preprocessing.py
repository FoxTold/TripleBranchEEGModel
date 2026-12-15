"""Signal preprocessing: band-pass -> Euclidean Alignment -> per-trial scaling.

All three are label-free and applied per session over all of its trials (test
trials included), exactly as in the original pipeline. Code is unchanged from
tbconformer/data/preprocessing.py and gdf_loader._preprocess.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(X: np.ndarray, lo: float, hi: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the time axis."""
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)


def euclidean_align(X: np.ndarray, eig_clip: str = "relative") -> np.ndarray:
    """Whiten one session by R^{-1/2}, R = mean trial covariance.

    eig_clip="relative" (default, 1e-12 * max eigenvalue) makes EA behave as
    defined. eig_clip="absolute" floors eigenvalues at 1e-10 — the old
    behaviour: on volt-scale GDF data (eigenvalues ~1e-13..1e-9) that floor
    swallows 21/22 eigenvalues, so EA does NOT whiten. Kept only so runs made
    before the fix (e.g. data/pre, cs4_aug) can be reproduced.
    """
    n, C, T = X.shape
    R = np.zeros((C, C), dtype=np.float64)
    for i in range(n):
        xi = X[i].astype(np.float64)
        R += xi @ xi.T / T
    R /= n
    eigvals, eigvecs = np.linalg.eigh(R)
    if eig_clip == "absolute":
        floor = 1e-10
    elif eig_clip == "relative":
        floor = max(eigvals.max(), 0.0) * 1e-12
    else:
        raise ValueError(f"Unknown eig_clip {eig_clip!r}; use 'absolute' or 'relative'")
    eigvals = np.clip(eigvals, floor, None)
    R_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return np.einsum("ij,njk->nik", R_inv_sqrt, X.astype(np.float64)).astype(np.float32)


def normalize_trials(X: np.ndarray, mode: str = "global") -> np.ndarray:
    """Per-trial scaling. 'global' = one trial-wide std (keeps C3/C4 power ratio),
    'channel' = per-channel z-score, 'none' = no scaling."""
    if mode == "none":
        return X.astype(np.float32)
    mu = X.mean(axis=-1, keepdims=True)
    if mode == "channel":
        sigma = X.std(axis=-1, keepdims=True)
    elif mode == "global":
        sigma = X.std(axis=(-2, -1), keepdims=True)
    else:
        raise ValueError(f"Unknown norm mode {mode!r}; use 'channel', 'global' or 'none'")
    return ((X - mu) / (sigma + 1e-8)).astype(np.float32)


def preprocess(X: np.ndarray, fs: float, bandpass_lo: float | None = 4.0,
               bandpass_hi: float | None = 40.0, align: bool = True,
               ea_clip: str = "relative", norm_mode: str = "global") -> np.ndarray:
    """The full chain, in the original order."""
    if bandpass_lo is not None:
        X = bandpass(X, bandpass_lo, bandpass_hi, fs)
    if align:
        X = euclidean_align(X, eig_clip=ea_clip)
    return normalize_trials(X, mode=norm_mode)
