"""STEP 1 — preprocessing: GDF -> filtered, aligned, normalised epochs.

One output file per subject-session, all four classes and every trial kept
(class selection and train/test splitting are the split step's job):

    <out_dir>/A01T.npz, A01E.npz, ...          stage = "preprocessed"
        X         float32 (n_trials, n_channels, 1000)
        y         int64   (n_trials,)   0..3, -1 if the label is unknown
        artifact  bool    (n_trials,)   GDF event 1023
        meta      JSON    dataset, subject, session, fs, ch_names, history[...]
    <out_dir>/manifest.json                    parameters + file list

Chain (per session, over all of its trials — label-free):
    Butterworth band-pass 4-40 Hz (order 4, zero-phase)
    -> Euclidean Alignment (--ea_clip)
    -> per-trial normalisation (--norm_mode, default 'global')

Examples:
    python preprocess.py
    python preprocess.py --subjects 1 2 --ea_clip absolute \
        --out_dir data/preprocessed/2a_absEA
"""

import argparse
from pathlib import Path

import numpy as np

from eegpipe import gdf
from eegpipe.io import history_entry, load_npz, save_npz, session_filename, write_json
from eegpipe.preprocessing import preprocess

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="2a", choices=["2a", "2b"])
    p.add_argument("--data_dir", default=str(ROOT / "BCICompetitionIVGDF"),
                   help="folder with the .gdf files")
    p.add_argument("--labels_dir", default=None,
                   help="folder with the E-session true-label .mat files "
                        "(default: <data_dir>/labels)")
    p.add_argument("--out_dir", default=None,
                   help="default: data/preprocessed/<dataset>")
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    p.add_argument("--sessions", nargs="+", default=["T", "E"], choices=["T", "E"])
    p.add_argument("--no_bandpass", action="store_true", help="skip the band-pass filter")
    p.add_argument("--bp_lo", type=float, default=4.0)
    p.add_argument("--bp_hi", type=float, default=40.0)
    p.add_argument("--no_align", action="store_true", help="skip Euclidean Alignment")
    p.add_argument("--ea_clip", default="relative", choices=["absolute", "relative"],
                   help="EA eigenvalue floor; 'relative' (default) = EA as defined, "
                        "'absolute' = old behaviour (floor 1e-10 clips 21/22 eigenvalues of "
                        "volt-scale data, so EA does not whiten; only to reproduce old runs)")
    p.add_argument("--norm_mode", default="global", choices=["global", "channel", "none"])
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    labels_dir = a.labels_dir or str(Path(a.data_dir) / "labels")
    out = Path(a.out_dir or ROOT / "data" / "preprocessed" / a.dataset)
    prefix = gdf.DATASET_PREFIX[a.dataset]
    params = {
        "bandpass": None if a.no_bandpass else [a.bp_lo, a.bp_hi],
        "align": not a.no_align, "ea_clip": a.ea_clip, "norm_mode": a.norm_mode,
    }
    print(f"Preprocessing {a.dataset} subjects {a.subjects} sessions {a.sessions}\n"
          f"  params: {params}\n  -> {out}")

    files = []
    for sid in a.subjects:
        for sess in a.sessions:
            path = out / session_filename(prefix, sid, sess)
            files.append(path.name)
            if path.exists() and not a.overwrite:
                old = load_npz(path)[1]["history"][-1]["params"]
                if old != params:
                    raise SystemExit(f"{path} exists with different params {old}; "
                                     f"use another --out_dir or --overwrite")
                print(f"  {path.name}: exists, skipped (--overwrite to redo)")
                continue
            X, y, art, ch_names, sources = gdf.read_session(
                a.data_dir, sid, sess, dataset=a.dataset, labels_dir=labels_dir)
            X = preprocess(X, fs=gdf.FS,
                           bandpass_lo=None if a.no_bandpass else a.bp_lo,
                           bandpass_hi=None if a.no_bandpass else a.bp_hi,
                           align=not a.no_align, ea_clip=a.ea_clip, norm_mode=a.norm_mode)
            meta = {
                "stage": "preprocessed", "dataset": a.dataset, "prefix": prefix,
                "subject": sid, "session": sess, "fs": gdf.FS,
                "n_channels": int(X.shape[1]), "n_times": int(X.shape[2]),
                "ch_names": ch_names, "source_files": sources,
                "history": [history_entry("preprocess", params)],
            }
            save_npz(path, {"X": X, "y": y, "artifact": art}, meta)
            counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
            print(f"  {path.name}: X{tuple(X.shape)}  labels {counts}  "
                  f"artifacts {int(art.sum())}")

    write_json(out / "manifest.json", {"stage": "preprocessed", "dataset": a.dataset,
                                       "params": params, "files": files})
    print("done.")


if __name__ == "__main__":
    main()
