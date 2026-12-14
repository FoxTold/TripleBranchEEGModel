"""Read raw MI epochs from the BCI Competition IV 2a / 2b .gdf files.

Only extraction happens here — no filtering, alignment or scaling; that is
preprocessing.py's job. The extraction itself is unchanged from the original
BCIIVGDFLoader:

    window   = 4 s from cue onset (1000 samples @ 250 Hz)
    channels = first 22 (2a, EOG dropped) or first 3 (2b, bipolar EEG)
    labels   = cue events 769-772 -> 0..3; E sessions carry 783 ("unknown")
               and get labels from A0nE.mat / B0nrrE.mat, else -1
    artifact = trial overlaps a 1023 (expert-rejected) event

Requires `mne`.
"""

from __future__ import annotations

from os.path import exists, join as pjoin
from pathlib import Path

import numpy as np
from scipy.io import loadmat

FS = 250
TRIAL_LENGTH = 1000          # 4 s x 250 Hz
N_EEG_2A = 22
N_EEG_2B = 3
CUE_TO_CLASS = {"769": 0, "770": 1, "771": 2, "772": 3}
UNKNOWN_CUE = "783"
ARTIFACT_CODE = "1023"

DATASET_PREFIX = {"2a": "A", "2b": "B"}


def read_session(data_dir: str, subject: int, session: str, dataset: str = "2a",
                 labels_dir: str | None = None):
    """Return (X, y, artifact, ch_names, source_files) for one subject-session.

    X float32 (n, C, 1000) in volts, y int64 (-1 where unknown), artifact bool.
    """
    import mne
    mne.set_log_level("ERROR")

    prefix = DATASET_PREFIX[dataset]
    is_2b = dataset == "2b"
    if is_2b:
        fpaths = sorted(Path(data_dir).glob(f"{prefix}{subject:02d}*{session}.gdf"))
        if not fpaths:
            raise FileNotFoundError(f"No {prefix}{subject:02d}*{session}.gdf in {data_dir}")
    else:
        fpath = Path(data_dir) / f"{prefix}{subject:02d}{session}.gdf"
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found")
        fpaths = [fpath]

    trials, labels, flags = [], [], []
    gdf_labels_present = False
    n_eeg, ch_names = None, None

    for fpath in fpaths:
        raw = mne.io.read_raw_gdf(str(fpath), preload=True)
        sig = raw.get_data()
        if n_eeg is None:
            if sig.shape[0] == 25:
                n_eeg = N_EEG_2A
            elif sig.shape[0] <= 10:
                n_eeg = min(N_EEG_2B, sig.shape[0])
            else:
                n_eeg = min(22, sig.shape[0])
            ch_names = list(raw.ch_names[:n_eeg])

        events, ev_id = mne.events_from_annotations(raw)
        code_of = {v: k for k, v in ev_id.items()}
        artifact_pos = [p for p, _, c in events if code_of.get(c) == ARTIFACT_CODE]

        for pos, _, code in events:
            name = code_of.get(code)
            if name in CUE_TO_CLASS:
                label = CUE_TO_CLASS[name]
                gdf_labels_present = True
            elif name == UNKNOWN_CUE:
                label = -1
            else:
                continue
            end = pos + TRIAL_LENGTH
            if end > sig.shape[1]:
                continue
            window = sig[:n_eeg, pos:end]
            if np.isnan(window).any():
                continue                                    # crosses a run boundary
            trials.append(window)
            labels.append(label)
            flags.append(any(abs(pos - ap) < TRIAL_LENGTH for ap in artifact_pos))

    if not trials:
        raise ValueError(f"No valid trials extracted from {fpaths}")

    X = np.stack(trials, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    art = np.array(flags, dtype=bool)

    if not gdf_labels_present:
        ext = _external_labels(data_dir, subject, session, labels_dir, prefix, is_2b)
        if ext is not None:
            if len(ext) != len(X):
                raise ValueError(f"Label count {len(ext)} != trial count {len(X)} "
                                 f"for {prefix}{subject:02d}{session}")
            y = ext.astype(np.int64)

    return X, y, art, ch_names, [str(p) for p in fpaths]


def _external_labels(data_dir, subject, session, labels_dir, prefix, is_2b):
    """True labels of an unlabelled (E) session from .mat files, 1-based -> 0-based."""
    def _read(path):
        mat = loadmat(str(path))
        key = next((k for k in ("classlabel", "label", "y") if k in mat), None)
        if key is None:
            raise KeyError(f"No classlabel/label/y in {path}")
        return np.asarray(mat[key]).ravel().astype(np.int64) - 1

    if is_2b:
        if not labels_dir:
            return None
        paths = sorted(Path(labels_dir).glob(f"{prefix}{subject:02d}*{session}.mat"))
        return np.concatenate([_read(p) for p in paths]) if paths else None

    for folder in (labels_dir, data_dir):
        if folder:
            cand = pjoin(folder, f"{prefix}{subject:02d}{session}.mat")
            if exists(cand):
                return _read(cand)
    return None
