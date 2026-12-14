"""STEP 3 — offline augmentation of the TRAIN part of every split file.

Input  : a split.py output folder (S??/run_??.npz, stage "split")
Output : same layout and schema, stage "augmented"; only X_train / y_train /
         id_train grow, val and test are copied untouched:

    <out_dir>/S01/run_00.npz
        X_train  = [originals | Zhang copies x factor | S&R trials]
        id_train   originals keep their id, copies get ":zhang<k>", S&R rows
                   are "sr:<class>"
        aug_kind  uint8 (n_train,)  0 = original, 1 = Zhang, 2 = S&R
    <out_dir>/manifest.json

Order and seeding match the original script exactly: the global NumPy RNG is
seeded with the run seed (meta["seed"]) before Zhang, S&R gets the same seed,
Zhang runs first and S&R recombines the Zhang-expanded set.

ONLINE augmentations (mixup, Gaussian noise) are NOT here — they are drawn
fresh every epoch, so they live in train.py (--mixup_alpha, --gauss_std).

Disk: the default x5 Zhang + x3 S&R grows the train set ~24x
(4-class cross-session: ~245 -> ~5900 trials, ~0.5 GB per run file).
train.py also accepts the split folder directly when no offline
augmentation is wanted.

Examples:
    python augment.py --in_dir data/splits/chronological_2cls
    python augment.py --in_dir ... --zhang_factor 0          # S&R only
    python augment.py --in_dir ... --zhang_factor 2 --sr_factor 0
"""

import argparse
import random
import shutil
from pathlib import Path

import numpy as np

from eegpipe.augmentation import segment_recombine, zhang_augment, zhang_noise_share
from eegpipe.io import CLASS_NAMES, find_run_files, history_entry, load_npz, save_npz, write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in_dir", required=True, help="output folder of split.py")
    p.add_argument("--out_dir", default=None,
                   help="default: <in_dir>_aug-z<zhang_factor>-sr<sr_factor>")
    p.add_argument("--subjects", type=int, nargs="+", default=None)
    p.add_argument("--zhang_factor", type=int, default=5, help="Zhang copies per trial (0 = off)")
    p.add_argument("--zhang_cutoff", type=float, default=100.0,
                   help="high-pass cutoff (Hz) of the swapped noise band; 100 = original "
                        "paper (needs broadband data: preprocess.py --no_bandpass)")
    p.add_argument("--zhang_order", type=int, default=8)
    p.add_argument("--allow_empty_zhang", action="store_true",
                   help="run Zhang even if the data were band-passed below --zhang_cutoff "
                        "(the swap is then ~a no-op, i.e. plain duplication)")
    p.add_argument("--sr_factor", type=int, default=3, help="S&R copies per class (0 = off)")
    p.add_argument("--sr_segments", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def augment_run(arr: dict, meta: dict, a) -> tuple[dict, dict]:
    seed = meta["seed"]
    random.seed(seed)
    np.random.seed(seed)

    X, y, ids = arr["X_train"], arr["y_train"], list(arr["id_train"])
    kind = [0] * len(y)
    n0 = len(y)

    if a.zhang_factor > 0:
        meta["zhang_noise_share"] = zhang_noise_share(X, fs=meta["fs"], cutoff=a.zhang_cutoff,
                                                      order=a.zhang_order)
        X, y = zhang_augment(X, y, factor=a.zhang_factor, fs=meta["fs"],
                             cutoff=a.zhang_cutoff, order=a.zhang_order)
        base = ids[:n0]
        for k in range(1, a.zhang_factor + 1):
            ids += [f"{i}:zhang{k}" for i in base]
        kind += [1] * (len(y) - n0)

    n1 = len(y)
    if a.sr_factor > 0:
        X, y = segment_recombine(X, y, factor=a.sr_factor, n_segments=a.sr_segments, seed=seed)
        ids += [f"sr:{CLASS_NAMES[c]}" for c in y[n1:]]
        kind += [2] * (len(y) - n1)

    out = dict(arr)
    out.update(X_train=X.astype(np.float32), y_train=y, id_train=np.array(ids),
               aug_kind=np.array(kind, dtype=np.uint8))
    params = {k: getattr(a, k) for k in
              ("zhang_factor", "zhang_cutoff", "zhang_order", "sr_factor", "sr_segments")}
    # In the single-script pipeline mixup's np.random.beta draws continue the
    # global NumPy stream right after Zhang consumed it. Save that state so
    # train.py can resume it and reproduce the original runs bit for bit.
    _, keys, pos, has_gauss, cached = np.random.get_state()
    new_meta = {**meta, "stage": "augmented",
                "np_rng_after_augment": {"keys": keys.tolist(), "pos": int(pos),
                                         "has_gauss": int(has_gauss),
                                         "cached_gaussian": float(cached)},
                "history": meta["history"] + [history_entry("augment", params)]}
    return out, new_meta


def main():
    a = parse_args()
    in_dir = Path(a.in_dir)
    out = Path(a.out_dir or f"{in_dir.as_posix().rstrip('/')}_aug-z{a.zhang_factor}-sr{a.sr_factor}")
    files = find_run_files(in_dir, a.subjects)
    if not files:
        raise SystemExit(f"no S??/run_??.npz in {in_dir}")
    print(f"Augment: Zhang x{a.zhang_factor} (cutoff {a.zhang_cutoff:g} Hz)  "
          f"S&R x{a.sr_factor} ({a.sr_segments} segments)\n  {in_dir} -> {out}")

    for f in files:
        dst = out / f.relative_to(in_dir)
        if dst.exists() and not a.overwrite:
            print(f"  {f.parent.name}/{f.name}: exists, skipped")
            continue
        arr, meta = load_npz(f)
        if meta["stage"] != "split":
            raise SystemExit(f"{f}: stage '{meta['stage']}', expected 'split' "
                             f"(augmenting twice is not supported)")
        if a.zhang_factor > 0:
            bp = next((h["params"].get("bandpass") for h in meta["history"]
                       if h["step"] == "preprocess"), None)
            if bp and bp[1] <= a.zhang_cutoff and not a.allow_empty_zhang:
                raise SystemExit(
                    f"{f}: data band-passed {bp[0]:g}-{bp[1]:g} Hz but --zhang_cutoff is "
                    f"{a.zhang_cutoff:g} Hz -> Zhang would swap ~nothing (plain duplication). "
                    f"Preprocess with --no_bandpass, lower --zhang_cutoff, or pass "
                    f"--allow_empty_zhang.")
        arr2, meta2 = augment_run(arr, meta, a)
        save_npz(dst, arr2, meta2)
        share = (f"  Zhang noise = {100 * meta2['zhang_noise_share']:.2f}% of train power"
                 if a.zhang_factor > 0 else "")
        print(f"  {f.parent.name}/{f.name}: train {len(arr['y_train'])} -> "
              f"{len(arr2['y_train'])}  (val {len(arr['y_val'])}, test {len(arr['y_test'])} "
              f"unchanged){share}")

    src_manifest = in_dir / "manifest.json"
    if src_manifest.exists():
        shutil.copy(src_manifest, out / "split_manifest.json")
    write_json(out / "manifest.json", {"stage": "augmented", "source": str(in_dir),
                                       "params": {k: getattr(a, k) for k in (
                                           "zhang_factor", "zhang_cutoff", "zhang_order",
                                           "sr_factor", "sr_segments")}})
    print("done.")


if __name__ == "__main__":
    main()
