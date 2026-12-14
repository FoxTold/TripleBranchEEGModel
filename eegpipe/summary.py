"""Aggregate per-run results of train.py into the experiment summary.

Reads   <exp>/S??/run_??/metrics.json + predictions.npz
Writes  <exp>/results.csv              per run + per-subject mean/std/best/ensemble
                                       + ALL mean/std/best_mean (same layout as the
                                       original within_session_results.csv)
        <exp>/confusion_matrices.npz   integer count matrices, key s01_run0 / s01_ensemble
        <exp>/confusion_matrices.csv   same numbers, long format
        <exp>/summary.json             headline numbers, machine readable

Ensemble: runs of one subject are softmax-averaged only when they share the
SAME test set (meta test_id equal) — automatically true for repeated runs on
one split and false for CV folds, so folds are never ensembled.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .io import CLASS_NAMES, write_json
from .metrics import compute_metrics, print_confusion_matrix


def collect(exp_dir: Path) -> dict[int, list[dict]]:
    res: dict[int, list[dict]] = {}
    for mpath in sorted(exp_dir.glob("S[0-9][0-9]/run_[0-9][0-9]/metrics.json")):
        m = json.loads(mpath.read_text())
        with np.load(mpath.parent / "predictions.npz", allow_pickle=False) as p:
            m["probs"], m["y_true"] = p["probs"], p["y_true"]
        res.setdefault(m["subject"], []).append(m)
    return res


def summarize(exp_dir: str | Path, ensemble: bool = True, verbose: bool = True) -> dict:
    exp_dir = Path(exp_dir)
    results = collect(exp_dir)
    if not results:
        raise FileNotFoundError(f"no S??/run_??/metrics.json under {exp_dir}")
    n_classes = next(iter(results.values()))[0]["n_classes"]
    names = CLASS_NAMES[:n_classes]

    ens: dict[int, dict] = {}
    for sid, runs in results.items():
        if ensemble and len(runs) > 1 and len({r["test_id"] for r in runs}) == 1:
            avg = np.mean([r["probs"] for r in runs], axis=0)
            ens[sid] = compute_metrics(runs[0]["y_true"], avg.argmax(1), n_classes)

    def subj(sid, key):
        return ens[sid][key] if sid in ens else float(np.mean([r[key] for r in results[sid]]))

    def best(runs):
        return max(runs, key=lambda r: r["accuracy"])

    sids = list(results)
    accs = [subj(s, "accuracy") for s in sids]
    kaps = [subj(s, "kappa") for s in sids]
    b_acc = [best(results[s])["accuracy"] for s in sids]
    b_kap = [best(results[s])["kappa"] for s in sids]
    multi = max(len(r) for r in results.values()) > 1

    if verbose:
        head = "Ensemble" if ens else "Mean-run"
        rule = "-" * (28 + (20 if multi else 0))
        print(f"\n{'=' * 66}\n  Summary: {exp_dir}\n{'=' * 66}")
        print(f"  {'Subj':>5}  {head:>8}  {'Kappa':>8}"
              + (f"  {'Best':>8}  {'BestKap':>8}" if multi else ""))
        print(f"  {rule}")
        for s, a, k, ba, bk in zip(sids, accs, kaps, b_acc, b_kap):
            print(f"  S{s:02d}    {a:.4f}    {k:.4f}" + (f"    {ba:.4f}    {bk:.4f}" if multi else ""))
        print(f"  {rule}")
        print(f"  Mean   {np.mean(accs):.4f}    {np.mean(kaps):.4f}"
              + (f"    {np.mean(b_acc):.4f}    {np.mean(b_kap):.4f}" if multi else ""))
        print(f"  Std    {np.std(accs):.4f}    {np.std(kaps):.4f}"
              + (f"    {np.std(b_acc):.4f}    {np.std(b_kap):.4f}" if multi else ""))
        if multi:
            print(f"  {rule}\n  best-mean acc {np.mean(b_acc):.4f}  "
                  f"(mean over subjects of each subject's best run)")
        print("=" * 66)
        for sid, em in ens.items():
            print_confusion_matrix(em["confusion_matrix"], title=f"S{sid:02d} ENSEMBLE")

    # ── results.csv ──────────────────────────────────────────────────────────
    blank = [""] * n_classes
    with open(exp_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "run", "seed", "accuracy", "kappa"] + [f"acc_{c}" for c in names])
        for sid, runs in results.items():
            for r in runs:
                w.writerow([sid, r["run"], r["seed"], f"{r['accuracy']:.4f}", f"{r['kappa']:.4f}"]
                           + [f"{v:.4f}" for v in r["per_class_accuracy"]])
            a = np.array([r["accuracy"] for r in runs])
            k = np.array([r["kappa"] for r in runs])
            w.writerow([sid, "mean", "", f"{a.mean():.4f}", f"{k.mean():.4f}"] + blank)
            if len(runs) > 1:
                b = best(runs)
                w.writerow([sid, "std", "", f"{a.std():.4f}", f"{k.std():.4f}"] + blank)
                w.writerow([sid, "best", b["seed"], f"{b['accuracy']:.4f}", f"{b['kappa']:.4f}"]
                           + [f"{v:.4f}" for v in b["per_class_accuracy"]])
            if sid in ens:
                e = ens[sid]
                w.writerow([sid, "ensemble", "", f"{e['accuracy']:.4f}", f"{e['kappa']:.4f}"]
                           + [f"{v:.4f}" for v in e["per_class_accuracy"]])
        w.writerow(["ALL", "mean", "", f"{np.mean(accs):.4f}", f"{np.mean(kaps):.4f}"] + blank)
        w.writerow(["ALL", "std", "", f"{np.std(accs):.4f}", f"{np.std(kaps):.4f}"] + blank)
        if multi:
            w.writerow(["ALL", "best_mean", "", f"{np.mean(b_acc):.4f}", f"{np.mean(b_kap):.4f}"] + blank)
            w.writerow(["ALL", "best_std", "", f"{np.std(b_acc):.4f}", f"{np.std(b_kap):.4f}"] + blank)

    # ── confusion matrices ───────────────────────────────────────────────────
    cms = {}
    for sid, runs in results.items():
        for r in runs:
            cms[f"s{sid:02d}_run{r['run']}"] = np.asarray(r["confusion_matrix"], dtype=np.int64)
        if sid in ens:
            cms[f"s{sid:02d}_ensemble"] = np.asarray(ens[sid]["confusion_matrix"], dtype=np.int64)
    np.savez(exp_dir / "confusion_matrices.npz", class_names=np.array(names), **cms)
    with open(exp_dir / "confusion_matrices.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "which", "true_class"] + [f"pred_{c}" for c in names])
        for key, cm in cms.items():
            s, which = key.split("_", 1)
            for i, row in enumerate(cm):
                w.writerow([s, which, names[i]] + [int(v) for v in row])

    summary = {
        "n_subjects": len(sids),
        "headline": "ensemble" if ens else "mean_run",
        "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
        "mean_kappa": float(np.mean(kaps)), "std_kappa": float(np.std(kaps)),
        "best_mean_acc": float(np.mean(b_acc)) if multi else None,
        "best_mean_kappa": float(np.mean(b_kap)) if multi else None,
        "per_subject": {f"S{s:02d}": {"acc": a, "kappa": k, "best_acc": ba,
                                      "n_runs": len(results[s])}
                        for s, a, k, ba in zip(sids, accs, kaps, b_acc)},
    }
    write_json(exp_dir / "summary.json", summary)
    if verbose:
        print(f"\nSaved -> {exp_dir / 'results.csv'}, confusion_matrices.{{npz,csv}}, summary.json")
    return summary
