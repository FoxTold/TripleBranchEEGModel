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

Example (= the old  train_within_session.py --protocol chronological
--n_classes 2 --branches spatial temporal frequency --no_ensemble --n_runs 2):
    python train.py --device cuda \
        --data_dir data/splits/chronological_2cls_aug-z5-sr3 \
        --branches spatial temporal frequency --no_ensemble
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from eegpipe.augmentation import AddGaussianNoise
from eegpipe.io import find_run_files, load_npz, write_json
from eegpipe.metrics import compute_metrics, print_confusion_matrix
from eegpipe.models import build_model, parse_model_args
from eegpipe.summary import summarize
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
    return p.parse_args()


def model_spec_args(a) -> dict:
    kw = parse_model_args(a.model_arg)
    if a.branches:
        if a.model.lower() != "tbconformer":
            raise SystemExit("--branches only applies to --model tbconformer")
        kw["branches"] = a.branches
    return kw


def train_run(a, path: Path, run_dir: Path, tcfg: TrainConfig, model_kwargs: dict) -> dict:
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

    trainer = Trainer(tcfg, model, train_loader, val_loader, device=a.device,
                      checkpoint_dir=run_dir, log_every=a.log_every)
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
    print("=" * 66)

    for f in files:
        sid, rid = int(f.parent.name[1:]), int(f.stem.split("_")[1])
        run_dir = out / f.parent.name / f"run_{rid:02d}"
        if (run_dir / "metrics.json").exists() and not a.overwrite:
            print(f"\n  S{sid:02d} run {rid}: already trained, skipped")
            continue
        print(f"\n  -- S{sid:02d} run {rid} --")
        r = train_run(a, f, run_dir, tcfg, model_kwargs)
        print(f"     acc={r['accuracy']:.4f}  kappa={r['kappa']:.4f}  "
              f"per-class={[f'{v:.3f}' for v in r['per_class_accuracy']]}")
        print_confusion_matrix(np.array(r["confusion_matrix"]), title=f"S{sid:02d} run {rid}")

    summarize(out, ensemble=not a.no_ensemble)


if __name__ == "__main__":
    main()
