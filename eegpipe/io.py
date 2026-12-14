"""On-disk format shared by every pipeline step.

Every step reads and writes the same container: an uncompressed ``.npz`` file
holding plain NumPy arrays plus one extra entry, ``meta``, which is a JSON
string. Nothing is pickled, so files load with ``allow_pickle=False`` and can
be opened from any language that reads .npy.

Three file kinds exist; ``meta["stage"]`` says which one a file is.

stage = "preprocessed"   (one file per subject-session, e.g. A01T.npz)
    X         float32 (n_trials, n_channels, n_times)  filtered/aligned/normalised
    y         int64   (n_trials,)  0..3 = L/R/F/T, -1 = label unknown
    artifact  bool    (n_trials,)  GDF event 1023 (expert-rejected trial)

stage = "split" | "augmented"   (one file per subject-run, e.g. S01/run_00.npz)
    X_train, y_train      training set (augmented: grown by Zhang / S&R)
    X_val,   y_val        early-stopping set, never augmented
    X_test,  y_test       held-out test set, never augmented
    id_train, id_val, id_test   str  trial ids "A01T:017" (session file : index
                          in that file); augmented copies get a suffix
                          (":zhang3", "sr:L") so every row stays traceable

``split`` and ``augmented`` files share one schema on purpose: train.py takes
either, so augmentation is an optional step, not a required one.

Common meta keys (all stages)
    stage, schema_version, dataset, subject, fs, n_channels, n_times,
    ch_names, history  (list of {"step", "params", "created"} records — every
    step appends its own parameters, so a file carries its full provenance)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

# Classes in BCI-IV label order (index = label)
CLASS_NAMES = ["L", "R", "F", "T"]


def save_npz(path: str | Path, arrays: dict[str, np.ndarray], meta: dict) -> Path:
    """Write ``arrays`` + ``meta`` (as JSON) to ``path``; creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "schema_version": SCHEMA_VERSION}
    if "meta" in arrays:
        raise ValueError("'meta' is a reserved key")
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def load_npz(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Return (arrays, meta) from a file written by :func:`save_npz`."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        arrays = {k: f[k] for k in f.files if k != "meta"}
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {meta.get('schema_version')} "
                         f"!= {SCHEMA_VERSION}")
    return arrays, meta


def history_entry(step: str, params: dict) -> dict:
    return {"step": step, "params": params,
            "created": datetime.now().isoformat(timespec="seconds")}


def session_filename(prefix: str, subject: int, session: str) -> str:
    """'A', 1, 'T' -> 'A01T.npz' (the name of the source .gdf, re-extended)."""
    return f"{prefix}{subject:02d}{session}.npz"


def run_filename(subject: int, run: int) -> str:
    return f"S{subject:02d}/run_{run:02d}.npz"


def find_run_files(root: str | Path, subjects=None, runs=None) -> list[Path]:
    """All S??/run_??.npz under ``root``, optionally filtered, sorted."""
    out = []
    for p in sorted(Path(root).glob("S[0-9][0-9]/run_[0-9][0-9].npz")):
        sid, rid = int(p.parent.name[1:]), int(p.stem.split("_")[1])
        if subjects and sid not in subjects:
            continue
        if runs is not None and rid not in runs:
            continue
        out.append(p)
    return out


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
