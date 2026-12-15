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
creates ONE Comet experiment per train.py call (all subjects/runs): per-epoch
curves S01/val_kappa ..., per-subject results results/S01_acc ..., headline
results/acc_mean, results/kappa_mean, a per-subject table and confusion
matrices, plus params and git commit + diff. Default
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
import dataclasses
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
from eegpipe.tracking import Tracker, check_comet, run_prefix
from eegpipe.training import (Trainer, TrainConfig, checkpoint_probs, enable_fast_math,
                              make_loader, set_seed)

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
    g.add_argument("--max_steps", type=int, default=None,
                   help="budget in optimizer steps instead of --epochs (converted per run "
                        "with that run's steps/epoch, so small and augmented train sets get "
                        "the same number of updates)")
    g.add_argument("--patience_steps", type=int, default=None,
                   help="early-stop patience in optimizer steps instead of --patience")
    g.add_argument("--lr_patience_steps", type=int, default=None,
                   help="ReduceLROnPlateau patience in optimizer steps instead of --lr_patience")
    g.add_argument("--min_steps", type=int, default=0,
                   help="never early-stop before this many optimizer steps")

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
    g.add_argument("--fast", action="store_true",
                   help="TF32 + cuDNN benchmark (non-deterministic; results no longer "
                        "bit-identical)")
    g.add_argument("--amp", action="store_true",
                   help="bf16 autocast: big win for conv-heavy nets (EEGInceptionMI ~3x), "
                        "none for TBConformer; changes numerics")
    g.add_argument("--cpu_loader", action="store_true",
                   help="use the torch DataLoader instead of keeping the data on the device")

    g = p.add_argument_group("experiment tracking")
    g.add_argument("--tracker", default=os.environ.get("EEGPIPE_TRACKER", "none"),
                   choices=["none", "comet"], help="default: $EEGPIPE_TRACKER or none")
    g.add_argument("--exp_name", default=None,
                   help="Comet experiment name (default: output folder name)")
    g.add_argument("--tags", nargs="+", default=[], help="extra Comet tags")
    g.add_argument("--note", default=None, help="free-text description of this experiment")
    g.add_argument("--comet_project", default=os.environ.get("COMET_PROJECT_NAME"),
                   help="default: $COMET_PROJECT_NAME, ~/.comet.config, else "
                        "'triplebrancheegmodel'")
    g.add_argument("--comet_workspace", default=os.environ.get("COMET_WORKSPACE"),
                   help="default: $COMET_WORKSPACE, ~/.comet.config, else 'foxtold'")
    g.add_argument("--comet_offline", action="store_true",
                   help="write the experiment to <out_dir>/comet_offline/*.zip; "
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


def steps_to_epochs(a, tcfg: TrainConfig, steps_per_epoch: int) -> tuple[TrainConfig, int]:
    """Turn the optional *_steps budgets into epoch counts for this run.

    Patience counted in epochs gives a 244-trial train set (1 step/epoch at
    batch 256) ~30 updates before early stopping, but the x24 augmented set
    ~700 — so 'augmentation gain' partly measures longer training. Step
    budgets give every variant the same number of updates.
    """
    spe = max(1, steps_per_epoch)
    ceil = lambda s: max(1, -(-s // spe))
    kw = {}
    if a.max_steps is not None:
        kw["n_epochs"] = ceil(a.max_steps)
    if a.patience_steps is not None:
        kw["early_stop_patience"] = ceil(a.patience_steps)
    if a.lr_patience_steps is not None:
        kw["lr_patience"] = ceil(a.lr_patience_steps)
    if a.min_steps:
        kw["min_epochs"] = ceil(a.min_steps)
    return (dataclasses.replace(tcfg, **kw) if kw else tcfg), spe


def train_run(a, path: Path, run_dir: Path, tcfg: TrainConfig, model_kwargs: dict,
              tracker: Tracker | None = None, prefix: str = "") -> dict:
    """Train + test one run file; ``prefix`` (e.g. 'S01') names its Comet metrics."""
    tracker = tracker or Tracker(enabled=False)
    arr, meta = load_npz(path)
    seed = meta["seed"] if a.seed is None else a.seed + meta["run"]
    set_seed(seed, deterministic=meta["deterministic"] if a.seed is None else True)
    st = meta.get("np_rng_after_augment")
    if st is not None and a.seed is None:
        # continue the NumPy stream where augment.py left it (mixup draws),
        # exactly as the original single-process script did
        np.random.set_state(("MT19937", np.array(st["keys"], dtype=np.uint32), st["pos"],
                             st["has_gauss"], st["cached_gaussian"]))

    if a.fast:
        enable_fast_math()
    transform = AddGaussianNoise(a.gauss_std) if a.gauss_std > 0 else None
    dev = None if a.cpu_loader else a.device
    train_loader = make_loader(arr["X_train"], arr["y_train"], tcfg.batch_size, True, transform,
                               device=dev)
    val_loader = make_loader(arr["X_val"], arr["y_val"], tcfg.batch_size, False, device=dev)
    tcfg, spe = steps_to_epochs(a, tcfg, len(train_loader))
    print(f"     steps/epoch={spe}  max_epochs={tcfg.n_epochs} (= {spe * tcfg.n_epochs} steps)  "
          f"patience={tcfg.early_stop_patience} ep  lr_patience={tcfg.lr_patience} ep  "
          f"min_epochs={tcfg.min_epochs}")

    model = build_model(a.model, n_channels=meta["n_channels"], n_times=meta["n_times"],
                        n_classes=meta["n_classes"], fs=meta["fs"], model_args=model_kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"     train={len(arr['y_train'])} ({meta['train_tag']}, {meta['stage']}) "
          f"val={len(arr['y_val'])} test={len(arr['y_test'])} ({meta['test_tag']})  "
          f"seed={seed}  params={n_params:,}")

    trainer = Trainer(tcfg, model, train_loader, val_loader, device=a.device,
                      checkpoint_dir=run_dir, log_every=a.log_every,
                      epoch_callback=lambda row: tracker.log_epoch(prefix, row),
                      amp=a.amp)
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
        "steps_per_epoch": spe, "steps_trained": spe * len(trainer.history),
        "run_train_config": tcfg.to_dict(),
        "n_params": n_params, "model": a.model, "model_args": model_kwargs,
        "eval_ckpt": a.eval_ckpt, "tta": a.tta,
        "data_file": str(path), "data_stage": meta["stage"], "data_history": meta["history"],
    }
    write_json(run_dir / "metrics.json", record)

    tracker.log_run_result(prefix, record)
    if a.comet_log_ckpt:
        for ck in ("best.pt", "last.pt"):
            tracker.log_model(f"{prefix}-{ck[:-3]}", run_dir / ck)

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
    step_mode = any(v is not None for v in (a.max_steps, a.patience_steps, a.lr_patience_steps))
    budget = (f"max_steps={a.max_steps} patience_steps={a.patience_steps} "
              f"lr_patience_steps={a.lr_patience_steps} min_steps={a.min_steps}  "
              f"(converted to epochs per run)" if step_mode or a.min_steps else
              f"epochs={a.epochs} patience={a.patience} (epochs)")
    print(f"  Budget   : {budget}")
    print(f"  Optim    : AdamW lr={a.lr} weight_decay={a.weight_decay} batch={a.batch_size} "
          f"grad_clip={a.grad_clip}")
    print(f"  LR sched : ReduceLROnPlateau(val_loss) factor={a.lr_factor} "
          f"patience={a.lr_patience if a.lr_patience_steps is None else str(a.lr_patience_steps) + ' steps'} "
          f"min_lr=1e-6")
    print(f"  Loss     : CE label_smoothing={a.label_smoothing}  monitor={a.monitor}")
    print(f"  Online   : mixup a={a.mixup_alpha}  gauss={a.gauss_std}  |  "
          f"eval={a.eval_ckpt} TTA={a.tta}  ensemble={not a.no_ensemble}")
    seed = f"override {a.seed} (+run)" if a.seed is not None else \
        f"from split file ({meta0['seed']}, deterministic={meta0.get('deterministic')})"
    print(f"  Seed     : {seed}")
    print(f"  Speed    : fast(TF32+cudnn.benchmark)={a.fast}  amp(bf16)={a.amp}  "
          f"loader={'DataLoader (CPU)' if a.cpu_loader else 'on device'}")
    hist = " -> ".join(f"{h['step']}{h.get('params', {})}" for h in meta0.get("history", []))
    print(f"  Data hist: {hist}")
    print(f"  Device   : {a.device}   ->  {out}")
    exp_name = a.exp_name or out.name
    if a.tracker != "none":
        print(f"  Tracking : {a.tracker}  experiment={exp_name}"
              + ("  (offline)" if a.comet_offline else ""))
    print("=" * 66)

    tracker = Tracker(
        enabled=a.tracker == "comet", name=exp_name,
        project=a.comet_project, workspace=a.comet_workspace,
        offline=a.comet_offline, offline_dir=out / "comet_offline", note=a.note,
        tags=[model_tag, meta0.get("protocol"), f"{meta0['n_classes']}cls", meta0["stage"],
              *[f"branch:{b}" for b in (a.branches or [])], *a.tags])
    subjects = sorted({int(f.parent.name[1:]) for f in files})
    tracker.log_params({"name": a.model, **model_kwargs}, prefix="model.")
    tracker.log_params(tcfg.to_dict(), prefix="train.")
    tracker.log_params({
        "dir": a.data_dir, "protocol": meta0.get("protocol"),
        "protocol_desc": meta0.get("protocol_desc"), "stage": meta0["stage"],
        "n_classes": meta0["n_classes"], "subjects": subjects,
        "n_run_files": len(files), "fs": meta0["fs"],
        "n_channels": meta0["n_channels"], "n_times": meta0["n_times"],
        "gauss_std": a.gauss_std}, prefix="data.")
    tracker.log_params({"ckpt": a.eval_ckpt, "tta": a.tta, "ensemble": not a.no_ensemble},
                       prefix="eval.")
    tracker.log_params({"seed_override": a.seed, "device": a.device, "out_dir": str(out)})
    tracker.log_params({"max_steps": a.max_steps, "patience_steps": a.patience_steps,
                        "lr_patience_steps": a.lr_patience_steps, "min_steps": a.min_steps,
                        "fast": a.fast, "amp": a.amp, "cpu_loader": a.cpu_loader},
                       prefix="train.")
    tracker.log_asset(out / "config.json")
    tracker.log_asset(data_dir / "manifest.json", "data_manifest.json")
    runs_per_subject = {s: sum(int(f.parent.name[1:]) == s for f in files) for s in subjects}
    n_params_logged = False

    for f in files:
        sid, rid = int(f.parent.name[1:]), int(f.stem.split("_")[1])
        run_dir = out / f.parent.name / f"run_{rid:02d}"
        if (run_dir / "metrics.json").exists() and not a.overwrite:
            print(f"\n  S{sid:02d} run {rid}: already trained, skipped")
            continue
        print(f"\n  -- S{sid:02d} run {rid} --")
        try:
            r = train_run(a, f, run_dir, tcfg, model_kwargs, tracker,
                          prefix=run_prefix(sid, rid, runs_per_subject[sid] > 1))
        except BaseException:
            tracker.end()          # marks the Comet experiment as crashed/stopped
            raise
        if not n_params_logged:
            tracker.log_params({"n_params": r["n_params"]}, prefix="model.")
            n_params_logged = True
        print(f"     acc={r['accuracy']:.4f}  kappa={r['kappa']:.4f}  "
              f"per-class={[f'{v:.3f}' for v in r['per_class_accuracy']]}")
        print_confusion_matrix(np.array(r["confusion_matrix"]), title=f"S{sid:02d} run {rid}")

    summary = summarize(out, ensemble=not a.no_ensemble)

    if tracker.enabled:
        tracker.log_final(out, summary, CLASS_NAMES[:meta0["n_classes"]])
        for fname in ("summary.json", "results.csv", "confusion_matrices.csv"):
            tracker.log_asset(out / fname)
        if tracker.url:
            print(f"\n  Comet: {tracker.url}")
    tracker.end()

if __name__ == "__main__":
    main()
