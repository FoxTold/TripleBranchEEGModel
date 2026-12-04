"""STEP 4 — train and evaluate one model per run file.

Input  : a split.py OR augment.py output folder (S??/run_??.npz)
Output :
    <out_dir>/config.json                 CLI args, model spec, data manifest
    <out_dir>/S01/run_00/best.pt, last.pt checkpoints
    <out_dir>/S01/run_00/history.csv      per-epoch train/val loss, acc, kappa, lr
    <out_dir>/S01/run_00/predictions.npz  probs (n_test, n_classes), y_true, y_pred, id_test
    <out_dir>/S01/run_00/metrics.json     acc, kappa, per-class acc, confusion matrix,
                                          seed, epochs, model + data provenance
    <out_dir>/results.csv, confusion_matrices.{npz,csv}, summary.json
                                          (written by eegpipe.summary, also
                                          available standalone as summarize.py)

Runs whose metrics.json already exists are skipped (resume after a crash /
train subjects in parallel into one folder); --overwrite retrains them.

Models (--model):
    tbconformer (default) | eegnet | shallowconvnet
    package.module:Class          e.g. braindecode.models:EEGNetv4
    path/to/my_model.py:MyNet     any nn.Module: (B, C, T) -> logits (B, n_classes)
Model hyper-parameters go through --model_arg KEY=VALUE (repeatable); for
tbconformer every TBConformerConfig field is accepted, e.g.
    --model_arg fusion_impl=gated --model_arg use_csp_filter=true
--branches is a shortcut for tbconformer's branch toggles.

Experiment tracking (optional, Comet — see eegpipe/tracking.py):
    --tracker comet [--exp_name NAME] [--tags a b] [--note "what I test"]
logs every run (params, per-epoch curves, test metrics, confusion matrix,
git commit + diff) plus one summary experiment per train.py call. Default
--tracker comes from $EEGPIPE_TRACKER (else "none"); the local files above are
written either way.

Example (= the old  train_within_session.py --protocol chronological
--n_classes 2 --branches spatial temporal frequency --no_ensemble --n_runs 2):
    python train.py --device cuda \
        --data_dir data/splits/chronological_2cls_aug-z5-sr3 \
        --branches spatial temporal frequency --no_ensemble
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from eegpipe.augmentation import AddGaussianNoise
from eegpipe.io import CLASS_NAMES, find_run_files, load_npz, write_json
from eegpipe.metrics import compute_metrics, print_confusion_matrix
from eegpipe.models import build_model, parse_model_args
from eegpipe.summary import summarize
from eegpipe.tracking import CometRun, check_comet
from eegpipe.training import (Trainer, TrainConfig, checkpoint_probs, make_loader,
                              set_seed)

ROOT = Path(__file__).resolve().parent


def parse_args():
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_argument_group("data / output")
    g.add_argument("--data_dir", required=True, help="split.py or augment.py output folder")
    g.add_argument("--out_dir", default=None,
                   help="default: experiments/<data_dir name>__<model>")
    g.add_argument("--subjects", type=int, nargs="+", default=None)
    g.add_argument("--runs", type=int, nargs="+", default=None, help="run indices to train")
    g.add_argument("--overwrite", action="store_true", help="retrain finished runs")

    g = p.add_argument_group("model")
    g.add_argument("--model", default="tbconformer",
                   help="built-in name, 'module.path:Name' or 'file.py:Name'")
    g.add_argument("--model_arg", action="extend", nargs="+", default=[], metavar="KEY=VALUE",
                   help="constructor kwarg for the model (repeatable)")
    g.add_argument("--branches", nargs="+", default=None,
                   choices=["temporal", "spatial", "frequency"],
                   help="tbconformer only: active branches")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=d.n_epochs)
    g.add_argument("--patience", type=int, default=d.early_stop_patience)
    g.add_argument("--lr", type=float, default=d.lr)
    g.add_argument("--batch_size", type=int, default=d.batch_size)
    g.add_argument("--weight_decay", type=float, default=d.weight_decay)
    g.add_argument("--label_smoothing", type=float, default=d.label_smoothing)
    g.add_argument("--grad_clip", type=float, default=d.grad_clip)
    g.add_argument("--lr_patience", type=int, default=d.lr_patience)
    g.add_argument("--lr_factor", type=float, default=d.lr_factor)
    g.add_argument("--monitor", default=d.monitor_metric, choices=["val_loss", "val_kappa"])

    g = p.add_argument_group("online augmentation (train batches only)")
    g.add_argument("--mixup_alpha", type=float, default=d.mixup_alpha, help="0 = off")
    g.add_argument("--gauss_std", type=float, default=0.0, help="0 = off")

    g = p.add_argument_group("evaluation")
    g.add_argument("--eval_ckpt", default="best_last", choices=["best_last", "best", "last"],
                   help="checkpoint(s) whose softmax is used on the test set")
    g.add_argument("--tta", action="store_true", help="average over time-shifted copies")
    g.add_argument("--no_ensemble", action="store_true",
                   help="summary: don't softmax-average runs that share a test set")

    g = p.add_argument_group("misc")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--seed", type=int, default=None,
                   help="override the per-run seed stored by split.py (run i -> seed+i)")
    g.add_argument("--log_every", type=int, default=10)

    g = p.add_argument_group("experiment tracking")
    g.add_argument("--tracker", default=os.environ.get("EEGPIPE_TRACKER", "none"),
                   choices=["none", "comet"], help="default: $EEGPIPE_TRACKER or none")
    g.add_argument("--exp_name", default=None,
                   help="group name in Comet (default: output folder name)")
    g.add_argument("--tags", nargs="+", default=[], help="extra Comet tags")
    g.add_argument("--note", default=None, help="free-text description of this experiment")
    g.add_argument("--comet_project", default=os.environ.get("COMET_PROJECT_NAME"),
                   help="default: $COMET_PROJECT_NAME or 'eeg-mi'")
    g.add_argument("--comet_workspace", default=os.environ.get("COMET_WORKSPACE"))
    g.add_argument("--comet_offline", action="store_true",
                   help="write experiments to <out_dir>/comet_offline/*.zip; "
                        "send later with  comet upload <file>.zip")
    g.add_argument("--comet_log_ckpt", action="store_true",
                   help="also upload best.pt / last.pt (can be large)")
    return p.parse_args()


def model_spec_args(a) -> dict:
    kw = parse_model_args(a.model_arg)
    if a.branches:
        if a.model.lower() != "tbconformer":
            raise SystemExit("--branches only applies to --model tbconformer")
        kw["branches"] = a.branches
    return kw


def start_tracking(a, name: str, group: str, out: Path, tags: list[str]) -> CometRun:
    return CometRun(enabled=a.tracker == "comet", name=name, group=group,
                    project=a.comet_project, workspace=a.comet_workspace,
                    offline=a.comet_offline, offline_dir=out / "comet_offline",
                    tags=tags + list(a.tags), note=a.note)


def train_run(a, path: Path, run_dir: Path, tcfg: TrainConfig, model_kwargs: dict,
              tracker: CometRun | None = None) -> dict:
    tracker = tracker or CometRun(enabled=False, name="", group="")
    arr, meta = load_npz(path)
    seed = meta["seed"] if a.seed is None else a.seed + meta["run"]
    set_seed(seed, deterministic=meta["deterministic"] if a.seed is None else True)
    st = meta.get("np_rng_after_augment")
    if st is not None and a.seed is None:
        # continue the NumPy stream where augment.py left it (mixup draws),
        # exactly as the original single-process script did
        np.random.set_state(("MT19937", np.array(st["keys"], dtype=np.uint32), st["pos"],
                             st["has_gauss"], st["cached_gaussian"]))

    transform = AddGaussianNoise(a.gauss_std) if a.gauss_std > 0 else None
    train_loader = make_loader(arr["X_train"], arr["y_train"], tcfg.batch_size, True, transform)
    val_loader = make_loader(arr["X_val"], arr["y_val"], tcfg.batch_size, False)

    model = build_model(a.model, n_channels=meta["n_channels"], n_times=meta["n_times"],
                        n_classes=meta["n_classes"], fs=meta["fs"], model_args=model_kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"     train={len(arr['y_train'])} ({meta['train_tag']}, {meta['stage']}) "
          f"val={len(arr['y_val'])} test={len(arr['y_test'])} ({meta['test_tag']})  "
          f"seed={seed}  params={n_params:,}")

    tracker.log_params({
        "subject": meta["subject"], "run": meta["run"], "seed": seed,
        "model": a.model, "n_params": n_params,
        "protocol": meta.get("protocol"), "protocol_desc": meta.get("protocol_desc"),
        "train_tag": meta.get("train_tag"), "test_tag": meta.get("test_tag"),
        "test_id": meta.get("test_id"), "data_stage": meta["stage"],
        "data_dir": a.data_dir, "data_file": str(path),
        "n_train": len(arr["y_train"]), "n_val": len(arr["y_val"]),
        "n_test": len(arr["y_test"]),
        "n_channels": meta["n_channels"], "n_times": meta["n_times"], "fs": meta["fs"],
    })
    tracker.log_params(tcfg.to_dict(), prefix="train.")
    tracker.log_params(model_kwargs, prefix="model.")
    tracker.log_params({k: v for k, v in vars(a).items() if not k.startswith("comet_")},
                       prefix="cli.")
    tracker.log_other("data_history", meta["history"])
    tracker.log_other("run_dir", str(run_dir))

    trainer = Trainer(tcfg, model, train_loader, val_loader, device=a.device,
                      checkpoint_dir=run_dir, log_every=a.log_every,
                      epoch_callback=tracker.log_epoch)
    trainer.run()

    probs = checkpoint_probs(trainer, arr["X_test"], a.eval_ckpt, tcfg.n_classes,
                             tcfg.batch_size, a.tta)
    y_true = arr["y_test"]
    y_pred = probs.argmax(1)
    m = compute_metrics(y_true, y_pred, tcfg.n_classes)

    np.savez(run_dir / "predictions.npz", probs=probs.astype(np.float32),
             y_true=y_true, y_pred=y_pred, id_test=arr["id_test"])
    with open(run_dir / "history.csv", "w", newline="") as f:
        if trainer.history:
            w = csv.DictWriter(f, fieldnames=list(trainer.history[0]))
            w.writeheader()
            w.writerows(trainer.history)
    record = {
        "subject": meta["subject"], "run": meta["run"], "seed": seed,
        "n_classes": tcfg.n_classes, "test_id": meta["test_id"],
        "accuracy": m["accuracy"], "kappa": m["kappa"],
        "per_class_accuracy": m["per_class_accuracy"],
        "confusion_matrix": m["confusion_matrix"].tolist(),
        "epochs_trained": len(trainer.history), "early_stopped": trainer.stopped_epoch is not None,
        "n_params": n_params, "model": a.model, "model_args": model_kwargs,
        "eval_ckpt": a.eval_ckpt, "tta": a.tta,
        "data_file": str(path), "data_stage": meta["stage"], "data_history": meta["history"],
    }
    write_json(run_dir / "metrics.json", record)

    names = CLASS_NAMES[:tcfg.n_classes]
    tracker.log_metrics({
        "test_accuracy": m["accuracy"], "test_kappa": m["kappa"],
        "epochs_trained": len(trainer.history),
        "best_val_kappa": max((h["val_kap"] for h in trainer.history), default=float("nan")),
        **{f"test_acc_{c}": v for c, v in zip(names, m["per_class_accuracy"])},
    })
    tracker.log_other("early_stopped", trainer.stopped_epoch is not None)
    tracker.log_confusion_matrix(y_true, y_pred, names,
                                 title=f"S{meta['subject']:02d} run {meta['run']} test")
    for fname in ("metrics.json", "history.csv", "predictions.npz"):
        tracker.log_asset(run_dir / fname)
    if a.comet_log_ckpt:
        for ck in ("best.pt", "last.pt"):
            tracker.log_model(f"{a.model.split(':')[-1]}-{ck[:-3]}", run_dir / ck)

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def main():
    a = parse_args()
    data_dir = Path(a.data_dir)
    files = find_run_files(data_dir, a.subjects, a.runs)
    if not files:
        raise SystemExit(f"no S??/run_??.npz in {data_dir}")

    meta0 = load_npz(files[0])[1]
    model_kwargs = model_spec_args(a)
    tcfg = TrainConfig(
        n_classes=meta0["n_classes"], batch_size=a.batch_size, lr=a.lr,
        weight_decay=a.weight_decay, n_epochs=a.epochs, early_stop_patience=a.patience,
        label_smoothing=a.label_smoothing, grad_clip=a.grad_clip, monitor_metric=a.monitor,
        lr_patience=a.lr_patience, lr_factor=a.lr_factor, mixup_alpha=a.mixup_alpha)

    model_tag = Path(a.model.split(":")[-1]).stem if ":" in a.model else a.model
    out = Path(a.out_dir or ROOT / "experiments" / f"{data_dir.name}__{model_tag}")
    if a.tracker == "comet":
        check_comet(a.comet_offline)
    # Fail fast on a bad --model / --model_arg before any training starts.
    build_model(a.model, meta0["n_channels"], meta0["n_times"], meta0["n_classes"],
                meta0["fs"], model_kwargs)

    manifest = data_dir / "manifest.json"
    write_json(out / "config.json", {
        "args": vars(a), "train_config": tcfg.to_dict(), "model_args": model_kwargs,
        "data_manifest": json.loads(manifest.read_text()) if manifest.exists() else None,
    })

    print("=" * 66)
    print(f"  Protocol : {meta0['protocol_desc']}  |  {meta0['n_classes']} classes")
    print(f"  Data     : {data_dir}  ({meta0['stage']}, {len(files)} run file(s))")
    print(f"  Model    : {a.model}  {model_kwargs or ''}")
    print(f"  Train    : epochs={a.epochs} patience={a.patience} batch={a.batch_size} "
          f"lr={a.lr} monitor={a.monitor}")
    print(f"  Online   : mixup a={a.mixup_alpha}  gauss={a.gauss_std}  |  "
          f"eval={a.eval_ckpt} TTA={a.tta}  ensemble={not a.no_ensemble}")
    print(f"  Device   : {a.device}   ->  {out}")
    group = a.exp_name or out.name
    tags = [model_tag.split(":")[-1], meta0.get("protocol"), f"{meta0['n_classes']}cls",
            meta0["stage"]] + [f"branch:{b}" for b in (a.branches or [])]
    if a.tracker != "none":
        print(f"  Tracking : {a.tracker}  group={group}"
              + ("  (offline)" if a.comet_offline else ""))
    print("=" * 66)

    for f in files:
        sid, rid = int(f.parent.name[1:]), int(f.stem.split("_")[1])
        run_dir = out / f.parent.name / f"run_{rid:02d}"
        if (run_dir / "metrics.json").exists() and not a.overwrite:
            print(f"\n  S{sid:02d} run {rid}: already trained, skipped")
            continue
        print(f"\n  -- S{sid:02d} run {rid} --")
        tracker = start_tracking(a, f"{group}/S{sid:02d}/run_{rid:02d}", group, out,
                                 tags + [f"S{sid:02d}"])
        try:
            r = train_run(a, f, run_dir, tcfg, model_kwargs, tracker)
        finally:
            tracker.end()
        print(f"     acc={r['accuracy']:.4f}  kappa={r['kappa']:.4f}  "
              f"per-class={[f'{v:.3f}' for v in r['per_class_accuracy']]}")
        print_confusion_matrix(np.array(r["confusion_matrix"]), title=f"S{sid:02d} run {rid}")

    summary = summarize(out, ensemble=not a.no_ensemble)

    if a.tracker != "none":
        tr = start_tracking(a, f"{group}/summary", group, out, tags + ["summary"])
        tr.log_params({"model": a.model, "data_dir": a.data_dir, "out_dir": str(out),
                       "n_run_files": len(files), "ensemble": not a.no_ensemble})
        tr.log_params(tcfg.to_dict(), prefix="train.")
        tr.log_params(model_kwargs, prefix="model.")
        tr.log_metrics({k: v for k, v in summary.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for s, v in summary["per_subject"].items():
            tr.log_metrics({"acc": v["acc"], "kappa": v["kappa"]}, prefix=f"{s}_")
        for fname in ("config.json", "summary.json", "results.csv", "confusion_matrices.csv"):
            tr.log_asset(out / fname)
        tr.log_asset(data_dir / "manifest.json", "data_manifest.json")
        if tr.url:
            print(f"  Comet summary: {tr.url}")
        tr.end()


if __name__ == "__main__":
    main()
