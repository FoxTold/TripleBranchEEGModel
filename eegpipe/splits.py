"""Evaluation protocols: which trials train, which validate, which test.

Each protocol reduces to a list of "folds" over one subject's trial pool:
(pool_idx, test_idx). Non-CV protocols have one fold that every run reuses
(same test set -> runs can be ensembled); CV protocols have K folds, one run
each. Every run then carves its own val slice from the pool with its seed.

The logic is a 1:1 port of final_scripts/train_within_session.py, including
the order of operations (artifact drop after the test split, chronological
tail-val, fixed split seed 42 when no --seed is given), so a split produced
here with the same seed selects exactly the same trials.

    protocol         sessions      test set
    cross_session    T (+E test)   all of session E                 (canonical T->E)
    single_session   T             stratified test_ratio of T       (or K folds)
    pooled_session   T+E merged    stratified test_ratio of T+E
    chronological    T | E | TE    last chrono_test_ratio, by recording time
    cv               T | E | TE    K chronological class-balanced blocks
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

PROTOCOLS = ["cross_session", "single_session", "pooled_session", "chronological", "cv"]


@dataclass
class Fold:
    pool_idx: np.ndarray     # indices into the subject pool (train + val candidates)
    test_idx: np.ndarray
    train_tag: str
    test_tag: str


def sessions_for(args) -> list[str]:
    p = args.protocol
    if p in ("cross_session", "pooled_session"):
        return ["T", "E"]
    if p == "single_session":
        return ["T"]
    s = args.chrono_session if p == "chronological" else args.cv_session
    return ["T", "E"] if s == "TE" else [s]


def chrono_balanced_folds(y: np.ndarray, k: int) -> list[np.ndarray]:
    """K contiguous-in-time folds, each with ~1/K of every class."""
    folds: list[list[np.ndarray]] = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        for f, part in enumerate(np.array_split(idx, k)):
            folds[f].append(part)
    return [np.sort(np.concatenate(f)) for f in folds]


def make_folds(args, y: np.ndarray, art: np.ndarray, session_of: np.ndarray) -> list[Fold]:
    """Folds over one subject's pool (already class-filtered, recording order).

    session_of[i] is 'T' or 'E' for trial i. Artifact-flagged trials are removed
    from the pool only (when args.drop_artifacts), never from the test set.
    """
    n = len(y)
    split_seed = args.seed if args.seed is not None else 42
    p = args.protocol

    def drop(pool):
        return pool[~art[pool]] if args.drop_artifacts else pool

    if p == "cross_session":
        pool = drop(np.flatnonzero(session_of == "T"))
        return [Fold(pool, np.flatnonzero(session_of == "E"), "T", "E")]

    if p in ("single_session", "pooled_session") and not (p == "single_session" and args.n_folds):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.test_ratio,
                                     random_state=split_seed)
        pool, test = next(sss.split(np.zeros(n), y))
        src = "T" if p == "single_session" else "T+E"
        return [Fold(drop(pool), test, src, f"{args.test_ratio:.0%} of {src}")]

    if p == "chronological":
        n_test = int(round(n * args.chrono_test_ratio))
        if not 0 < n_test < n:
            raise ValueError(f"--chrono_test_ratio {args.chrono_test_ratio} leaves "
                             f"{n_test} test trials out of {n}")
        cut = n - n_test
        s = args.chrono_session
        return [Fold(drop(np.arange(cut)), np.arange(cut, n),
                     f"first {1 - args.chrono_test_ratio:.0%} of {s}",
                     f"last {args.chrono_test_ratio:.0%} of {s}")]

    # K-fold: cv, or single_session --n_folds
    k = args.n_folds
    if p == "cv" and not args.cv_random:
        tests = chrono_balanced_folds(y, k)
        splits = [(np.setdiff1d(np.arange(n), te), te) for te in tests]
    else:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=split_seed)
        splits = list(skf.split(np.zeros(n), y))
    s = args.cv_session if p == "cv" else "T"
    return [Fold(drop(tr), te, f"{k - 1}/{k} of {s}", f"1/{k} of {s}")
            for tr, te in splits]


def carve_val(args, pool: np.ndarray, y: np.ndarray, seed: int):
    """Split a pool into (train_idx, val_idx), both indices into the subject pool.

    chronological (default): val = the chronological TAIL of the pool (no
    look-ahead, closest in time to the test block). Elsewhere: stratified
    random sample drawn with the run seed.
    """
    if args.protocol == "chronological" and not args.chrono_val_random:
        n_val = max(1, int(round(len(pool) * args.val_ratio)))
        cut = len(pool) - n_val
        return pool[:cut], pool[cut:]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_ratio, random_state=seed)
    tr, va = next(sss.split(np.zeros(len(pool)), y[pool]))
    return pool[tr], pool[va]


def describe(args) -> str:
    p = args.protocol
    if p == "cv":
        how = "shuffled stratified" if args.cv_random else "chronological, class-balanced"
        return f"CV ({args.n_folds}-fold over session {args.cv_session}, {how})"
    if p == "single_session" and args.n_folds:
        return f"single-session ({args.n_folds}-fold CV over T)"
    if p == "single_session":
        return f"single-session (train/val/test from T, test={args.test_ratio:.0%})"
    if p == "pooled_session":
        return f"pooled-session (train/val/test from T+E, test={args.test_ratio:.0%})"
    if p == "chronological":
        return (f"chronological / CO (session {args.chrono_session}, first "
                f"{1 - args.chrono_test_ratio:.0%} train, last {args.chrono_test_ratio:.0%} test)")
    return "cross-session (train on T, test on E)"
