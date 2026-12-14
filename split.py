"""STEP 2 — split: preprocessed sessions -> train / val / test per run.

One output file per subject and run (or CV fold):

    <out_dir>/S01/run_00.npz                   stage = "split"
        X_train, y_train, X_val, y_val, X_test, y_test
        id_train, id_val, id_test   trial ids "A01T:017" -> source file : index
        meta  JSON  protocol, n_classes, seed, train/test tags, test_id, history[...]
    <out_dir>/manifest.json

What a "run" is:
  * cross_session / single_session / pooled_session / chronological:
    --n_runs runs share ONE test set and differ in their val slice and seed
    (so train.py can ensemble them);
  * cv, or single_session with --n_folds K: one run per fold.

The seed of every run is fixed HERE and stored in meta["seed"]; augment.py
and train.py reuse it, so  split -> augment -> train  reproduces the original
single-script run with the same --seed. Without --seed a random one is drawn
per run (and recorded), as in the original script.

Examples:
    python split.py --protocol chronological --n_classes 2 --n_runs 2
    python split.py --protocol cross_session --n_runs 5 --seed 0
    python split.py --protocol cv --cv_folds 5
"""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np

from eegpipe import splits
from eegpipe.io import (history_entry, load_npz, run_filename, save_npz,
                        session_filename, write_json)

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in_dir", default=str(ROOT / "data" / "preprocessed" / "2a"),
                   help="output folder of preprocess.py")
    p.add_argument("--out_dir", default=None,
                   help="default: data/splits/<protocol>_<n>cls")
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    p.add_argument("--n_classes", type=int, default=None,
                   help="keep labels < n_classes (default 4 for 2a, 2 for 2b)")
    p.add_argument("--protocol", default="cross_session", choices=splits.PROTOCOLS)
    p.add_argument("--n_runs", type=int, default=1,
                   help="runs per subject (ignored by fold protocols)")
    p.add_argument("--seed", type=int, default=None,
                   help="base seed: run i gets seed+i and deterministic cuDNN. "
                        "Omit for a random seed per run (recorded in meta)")
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.3,
                   help="single_session / pooled_session test fraction")
    p.add_argument("--chrono_test_ratio", type=float, default=0.2)
    p.add_argument("--chrono_session", default="T", choices=["T", "E", "TE"])
    p.add_argument("--chrono_val_random", action="store_true",
                   help="chronological: random stratified val instead of the pool's tail")
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--cv_session", default="T", choices=["T", "E", "TE"])
    p.add_argument("--cv_random", action="store_true",
                   help="cv: shuffled StratifiedKFold instead of chronological blocks")
    p.add_argument("--n_folds", type=int, default=None,
                   help="single_session: K-fold CV over T instead of one test split")
    p.add_argument("--drop_artifacts", action="store_true",
                   help="drop 1023-flagged trials from train/val (test always kept whole)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_subject(in_dir: Path, prefix: str, sid: int, sessions, n_classes):
    """Concatenate class-filtered sessions in recording order."""
    Xs, ys, arts, sess_of, ids, meta0 = [], [], [], [], [], None
    for s in sessions:
        arr, meta = load_npz(in_dir / session_filename(prefix, sid, s))
        meta0 = meta0 or meta
        y = arr["y"]
        keep = y < n_classes
        if (y[keep] < 0).any():
            raise SystemExit(f"{prefix}{sid:02d}{s}: labels unknown (-1) - preprocess "
                             f"with the true-label .mat files in --labels_dir")
        idx = np.flatnonzero(keep)
        Xs.append(arr["X"][keep]); ys.append(y[keep]); arts.append(arr["artifact"][keep])
        sess_of.append(np.full(len(idx), s))
        ids.extend(f"{prefix}{sid:02d}{s}:{i:03d}" for i in idx)
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(arts),
            np.concatenate(sess_of), np.array(ids), meta0)


def main():
    a = parse_args()
    in_dir = Path(a.in_dir)
    manifest = json.loads((in_dir / "manifest.json").read_text())
    dataset = manifest["dataset"]
    prefix = {"2a": "A", "2b": "B"}[dataset]
    if a.n_classes is None:
        a.n_classes = 4 if dataset == "2a" else 2

    fold_protocol = a.protocol == "cv" or (a.protocol == "single_session" and a.n_folds)
    if a.protocol == "cv":
        a.n_folds = a.n_folds or a.cv_folds
        if a.n_folds < 2:
            raise SystemExit("--protocol cv needs at least 2 folds")
    elif a.n_folds is not None and a.protocol != "single_session":
        raise SystemExit("--n_folds only works with --protocol single_session or cv")

    out = Path(a.out_dir or ROOT / "data" / "splits" / f"{a.protocol}_{a.n_classes}cls")
    desc = splits.describe(a)
    params = {k: v for k, v in vars(a).items() if k not in ("in_dir", "out_dir", "overwrite", "subjects")}
    print(f"Split: {desc}\n  n_classes={a.n_classes}  "
          f"{'folds=' + str(a.n_folds) if fold_protocol else 'runs=' + str(a.n_runs)}  "
          f"seed={a.seed}\n  {in_dir} -> {out}")

    for sid in a.subjects:
        sdir = out / f"S{sid:02d}"
        if sdir.exists():
            if not a.overwrite:
                print(f"  S{sid:02d}: exists, skipped (--overwrite to redo)")
                continue
            shutil.rmtree(sdir)

        X, y, art, sess_of, ids, src_meta = load_subject(
            in_dir, prefix, sid, splits.sessions_for(a), a.n_classes)
        folds = splits.make_folds(a, y, art, sess_of)
        n_iter = len(folds) if fold_protocol else a.n_runs

        for run in range(n_iter):
            fold = folds[run] if fold_protocol else folds[0]
            if a.seed is not None:
                seed, deterministic = a.seed + run, True
            else:
                seed, deterministic = random.randint(0, 9999), False
            tr, va = splits.carve_val(a, fold.pool_idx, y, seed)
            te = fold.test_idx
            test_id = hashlib.sha1("|".join(ids[te]).encode()).hexdigest()[:16]
            meta = {
                "stage": "split", "dataset": dataset, "subject": sid, "run": run,
                "seed": seed, "deterministic": deterministic,
                "n_classes": a.n_classes, "protocol": a.protocol, "protocol_desc": desc,
                "train_tag": fold.train_tag, "test_tag": fold.test_tag, "test_id": test_id,
                "is_fold": bool(fold_protocol),
                "fs": src_meta["fs"], "n_channels": src_meta["n_channels"],
                "n_times": src_meta["n_times"], "ch_names": src_meta["ch_names"],
                "history": src_meta["history"] + [history_entry("split", params)],
            }
            save_npz(out / run_filename(sid, run), {
                "X_train": X[tr], "y_train": y[tr], "id_train": ids[tr],
                "X_val": X[va], "y_val": y[va], "id_val": ids[va],
                "X_test": X[te], "y_test": y[te], "id_test": ids[te],
            }, meta)
            print(f"  S{sid:02d} run {run}: seed={seed}  train={len(tr)} val={len(va)} "
                  f"test={len(te)}  ({fold.train_tag} -> {fold.test_tag})")

    write_json(out / "manifest.json", {"stage": "split", "source": str(in_dir),
                                       "dataset": dataset, "protocol_desc": desc,
                                       "params": params})
    print("done.")


if __name__ == "__main__":
    main()
