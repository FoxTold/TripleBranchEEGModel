"""Optional experiment tracking (Comet) for train.py.

One ``train.py`` call = ONE Comet experiment, whatever the number of subjects
and runs. Its name is --exp_name (default: the output folder name, e.g.
``cross_session_4cls_aug__tbconformer``), so in the Comet project table every
row is one model/configuration and the columns compare directly.

Metric names
------------
headline (after all runs; these are the columns to compare models by)
    results/acc_mean, results/acc_std, results/kappa_mean, results/kappa_std
    results/S01_acc, results/S01_kappa, ... results/S09_*
    results/acc_by_subject, results/kappa_by_subject
                    the same per-subject numbers logged with step = subject
                    number, i.e. a chart "accuracy vs subject" in one panel
    (subject value = softmax ensemble of its runs when they share a test set,
     otherwise mean over runs — exactly as in summary.json / results.csv)

per run, live (prefix S01, or S01_r0, S01_r1 ... when a subject has >1 run)
    S01/train_loss, S01/val_loss, S01/train_acc, S01/val_acc,
    S01/train_kappa, S01/val_kappa, S01/lr      step = epoch
    S01/test_acc, S01/test_kappa, S01/epochs    once, when the run finishes

Also logged: parameters (model.*, train.*, data.*, eval.*), a data table
results_per_subject.csv (acc, kappa, per-class acc per subject + mean/std),
one confusion matrix per subject + "ALL subjects", config.json, summary.json,
results.csv and the data manifest as assets. Comet itself records the git
commit + uncommitted diff, installed packages and GPU/CPU.

Credentials are never passed on the command line: Comet reads them from
COMET_API_KEY or ~/.comet.config. Where experiments go (first match wins):
--comet_workspace/--comet_project, $COMET_WORKSPACE/$COMET_PROJECT_NAME,
~/.comet.config, DEFAULT_WORKSPACE/DEFAULT_PROJECT below.

The local files written by train.py remain the source of truth: a tracking
error is printed as a warning and never stops training.
"""

from __future__ import annotations

import functools
import json
import warnings
from pathlib import Path

import numpy as np

# https://www.comet.com/foxtold/triplebrancheegmodel
DEFAULT_WORKSPACE = "foxtold"
DEFAULT_PROJECT = "triplebrancheegmodel"

# Trainer.history keys -> metric names
_EPOCH_KEYS = {"train_loss": "train_loss", "val_loss": "val_loss",
               "train_acc": "train_acc", "val_acc": "val_acc",
               "train_kap": "train_kappa", "val_kap": "val_kappa", "lr": "lr"}


def _resolve(value: str | None, config_key: str, default: str) -> str:
    """CLI/env value, else ~/.comet.config, else the repo default."""
    if value:
        return value
    try:
        import comet_ml
        return comet_ml.get_config()[config_key] or default
    except Exception:  # noqa: BLE001
        return default


def _flatten(d: dict, prefix: str = "") -> dict:
    """Nested dict -> flat {'a.b': value}; lists/None become JSON strings."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (list, tuple)) or v is None:
            out[key] = json.dumps(v, default=str)
        elif isinstance(v, np.generic):
            out[key] = v.item()
        elif isinstance(v, Path):
            out[key] = str(v)
        else:
            out[key] = v
    return out


def _safe(fn):
    """Tracking problems become warnings, never crash training."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if self.exp is None:
            return None
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] {fn.__name__} failed: {e}", stacklevel=2)
            return None
    return wrapper


def check_comet(offline: bool) -> None:
    """Fail fast (before any training) if Comet is not usable."""
    try:
        import comet_ml
    except ImportError:
        raise SystemExit("--tracker comet needs the comet_ml package:  pip install comet_ml")
    if offline:
        return
    try:
        key = comet_ml.get_config()["comet.api_key"]
    except Exception:  # noqa: BLE001  (config API differs between versions)
        return
    if not key:
        raise SystemExit(
            "Comet API key not found. Set it once with  comet login  (or put it in "
            "~/.comet.config, or set COMET_API_KEY), or use --comet_offline.")


def run_prefix(subject: int, run: int, multi_run: bool) -> str:
    return f"S{subject:02d}_r{run}" if multi_run else f"S{subject:02d}"


class Tracker:
    """One Comet experiment for one train.py call; no-op when disabled."""

    def __init__(self, enabled: bool, name: str = "", project: str | None = None,
                 workspace: str | None = None, offline: bool = False,
                 offline_dir: str | Path = "comet_offline", tags: list | None = None,
                 note: str | None = None):
        self.exp = None
        if not enabled:
            return
        try:
            import comet_ml
            common = dict(
                project_name=_resolve(project, "comet.project_name", DEFAULT_PROJECT),
                workspace=_resolve(workspace, "comet.workspace", DEFAULT_WORKSPACE),
                # our own params/metrics are logged explicitly; framework
                # auto-logging would only add duplicates and noise
                auto_param_logging=False, auto_metric_logging=False,
                auto_output_logging="simple",
                log_git_metadata=True, log_git_patch=True,
                log_env_details=True, log_env_gpu=True, log_env_cpu=True)
            if offline:
                Path(offline_dir).mkdir(parents=True, exist_ok=True)
                self.exp = comet_ml.OfflineExperiment(offline_directory=str(offline_dir),
                                                      **common)
            else:
                self.exp = comet_ml.Experiment(**common)
            self.exp.set_name(name)
            if tags:
                self.exp.add_tags([str(t) for t in tags if t])
            if note:
                self.exp.log_other("note", note)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] could not start experiment '{name}': {e}", stacklevel=2)
            self.exp = None

    @property
    def enabled(self) -> bool:
        return self.exp is not None

    @property
    def url(self) -> str | None:
        return getattr(self.exp, "url", None) if self.exp is not None else None

    # ── setup ────────────────────────────────────────────────────────────────
    @_safe
    def log_params(self, params: dict, prefix: str = "") -> None:
        self.exp.log_parameters(_flatten(params, prefix))

    @_safe
    def log_other(self, key: str, value) -> None:
        self.exp.log_other(key, value if isinstance(value, (int, float, str, bool))
                           else json.dumps(value, default=str))

    @_safe
    def log_asset(self, path: str | Path, name: str | None = None) -> None:
        path = Path(path)
        if path.exists():
            self.exp.log_asset(str(path), file_name=name or path.name)

    @_safe
    def log_model(self, name: str, path: str | Path) -> None:
        path = Path(path)
        if path.exists():
            self.exp.log_model(name, str(path))

    # ── during training ──────────────────────────────────────────────────────
    @_safe
    def log_epoch(self, prefix: str, row: dict) -> None:
        """One row of Trainer.history under <prefix>/..., step = epoch."""
        epoch = int(row["epoch"])
        self.exp.log_metrics({f"{prefix}/{_EPOCH_KEYS.get(k, k)}": v
                              for k, v in row.items() if k != "epoch"},
                             step=epoch, epoch=epoch)

    @_safe
    def log_run_result(self, prefix: str, record: dict) -> None:
        self.exp.log_metrics({f"{prefix}/test_acc": record["accuracy"],
                              f"{prefix}/test_kappa": record["kappa"],
                              f"{prefix}/epochs": record["epochs_trained"]})

    # ── after all runs ───────────────────────────────────────────────────────
    @_safe
    def log_final(self, out_dir: Path, summary: dict, class_names: list[str]) -> None:
        """Headline metrics, per-subject table and confusion matrices.

        Built from summary.json + confusion_matrices.npz, so runs trained in an
        earlier (resumed) call are included too.
        """
        per = summary["per_subject"]
        self.exp.log_metrics({
            "results/acc_mean": summary["mean_acc"], "results/acc_std": summary["std_acc"],
            "results/kappa_mean": summary["mean_kappa"],
            "results/kappa_std": summary["std_kappa"],
            "results/n_subjects": summary["n_subjects"],
            **{f"results/{s}_acc": v["acc"] for s, v in per.items()},
            **{f"results/{s}_kappa": v["kappa"] for s, v in per.items()},
        })
        for s, v in per.items():
            sid = int(s[1:])
            self.exp.log_metric("results/acc_by_subject", v["acc"], step=sid)
            self.exp.log_metric("results/kappa_by_subject", v["kappa"], step=sid)

        cms = {}
        cm_file = out_dir / "confusion_matrices.npz"
        if cm_file.exists():
            with np.load(cm_file, allow_pickle=False) as z:
                for s in per:
                    k = s.lower()
                    if f"{k}_ensemble" in z:          # ensemble of the runs
                        cms[s] = z[f"{k}_ensemble"]
                    else:                             # CV folds / single run: sum
                        runs = [z[n] for n in z.files if n.startswith(f"{k}_run")]
                        if runs:
                            cms[s] = np.sum(runs, axis=0)

        rows = []
        for s, v in per.items():
            cm = cms.get(s)
            pc = (np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist() if cm is not None \
                else [float("nan")] * len(class_names)
            rows.append([s, round(v["acc"], 4), round(v["kappa"], 4),
                         round(v["best_acc"], 4), v["n_runs"]] + [round(x, 4) for x in pc])
        blank = [""] * (2 + len(class_names))
        rows.append(["mean", round(summary["mean_acc"], 4),
                     round(summary["mean_kappa"], 4)] + blank)
        rows.append(["std", round(summary["std_acc"], 4),
                     round(summary["std_kappa"], 4)] + blank)
        self.exp.log_table("results_per_subject.csv", rows,
                           headers=["subject", "acc", "kappa", "best_run_acc", "n_runs"]
                           + [f"acc_{c}" for c in class_names])

        for s, cm in cms.items():
            self.exp.log_confusion_matrix(matrix=cm.astype(int).tolist(), labels=class_names,
                                          title=f"{s} test", file_name=f"cm_{s}.json")
        if cms:
            total = np.sum(list(cms.values()), axis=0)
            self.exp.log_confusion_matrix(matrix=total.astype(int).tolist(),
                                          labels=class_names, title="ALL subjects test",
                                          file_name="cm_ALL.json")

    def end(self) -> None:
        if self.exp is None:
            return
        try:
            self.exp.end()
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] end failed: {e}", stacklevel=2)
        self.exp = None
