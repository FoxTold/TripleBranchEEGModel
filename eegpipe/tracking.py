"""Optional experiment tracking (Comet) for train.py.

Layout in Comet
---------------
One ``train.py`` call = one *group* (default: the output folder name, e.g.
``cross_session_4cls__tbconformer``). Inside it:

    <group>/S01/run_00 ...   one Comet experiment per trained run file:
                             all hyper-parameters, per-epoch curves, test
                             accuracy/kappa, confusion matrix, metrics.json,
                             history.csv (+ checkpoints with --comet_log_ckpt)
    <group>/summary          one experiment with the aggregated results
                             (mean/std acc + kappa, per-subject), results.csv,
                             summary.json, confusion_matrices.csv

Every experiment carries the parameter ``group`` and the tags model / protocol
/ n_classes / user tags, so the Comet project view can be grouped and
filtered by them. Git commit + uncommitted diff, the installed packages and
the GPU/CPU are recorded by Comet automatically.

Credentials are never passed on the command line; Comet reads them from the
environment (COMET_API_KEY, COMET_WORKSPACE) or from ~/.comet.config.

The local files written by train.py remain the source of truth: a tracking
error is printed as a warning and never stops training.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

DEFAULT_PROJECT = "eeg-mi"


def _flatten(d: dict, prefix: str = "") -> dict:
    """Nested dict -> flat {'a.b': value}; lists/None become JSON strings."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (list, tuple)) or v is None:
            out[key] = json.dumps(v, default=str)
        elif isinstance(v, (np.generic,)):
            out[key] = v.item()
        elif isinstance(v, Path):
            out[key] = str(v)
        else:
            out[key] = v
    return out


def _safe(fn):
    """Decorator: tracking problems become warnings, never crash training."""
    def wrapper(self, *args, **kwargs):
        if self.exp is None:
            return None
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] {fn.__name__} failed: {e}", stacklevel=2)
            return None
    wrapper.__name__ = fn.__name__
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
            "~/.comet.config, or export COMET_API_KEY=...), or use --comet_offline.")


class CometRun:
    """One Comet experiment. All methods are no-ops when tracking is off."""

    def __init__(self, enabled: bool, name: str, group: str, project: str | None = None,
                 workspace: str | None = None, offline: bool = False,
                 offline_dir: str | Path = "comet_offline", tags: list[str] | None = None,
                 note: str | None = None):
        self.exp = None
        if not enabled:
            return
        try:
            import comet_ml
            common = dict(project_name=project or DEFAULT_PROJECT, workspace=workspace,
                          # our own params/metrics are logged explicitly below;
                          # framework auto-logging would only duplicate them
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
            self.exp.log_parameter("group", group)
            self.exp.log_other("group", group)
            if tags:
                self.exp.add_tags([str(t) for t in tags if t])
            if note:
                self.exp.log_other("note", note)
                self.exp.log_text(note, metadata={"kind": "note"})
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] could not start experiment '{name}': {e}", stacklevel=2)
            self.exp = None

    @property
    def url(self) -> str | None:
        if self.exp is None:
            return None
        return getattr(self.exp, "url", None)

    @_safe
    def log_params(self, params: dict, prefix: str = "") -> None:
        self.exp.log_parameters(_flatten(params, prefix))

    @_safe
    def log_other(self, key: str, value) -> None:
        self.exp.log_other(key, value if isinstance(value, (int, float, str, bool))
                           else json.dumps(value, default=str))

    @_safe
    def log_epoch(self, row: dict) -> None:
        """One row of Trainer.history (epoch, lr, train_*/val_*)."""
        epoch = int(row["epoch"])
        metrics = {k: v for k, v in row.items() if k != "epoch"}
        self.exp.log_metrics(metrics, step=epoch, epoch=epoch)

    @_safe
    def log_metrics(self, metrics: dict, prefix: str = "") -> None:
        self.exp.log_metrics({f"{prefix}{k}": v for k, v in metrics.items()})

    @_safe
    def log_confusion_matrix(self, y_true, y_pred, labels: list[str], title: str) -> None:
        self.exp.log_confusion_matrix(y_true=[int(v) for v in y_true],
                                      y_predicted=[int(v) for v in y_pred],
                                      labels=labels, title=title,
                                      file_name=f"{title.replace(' ', '_')}.json")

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

    def end(self) -> None:
        if self.exp is None:
            return
        try:
            self.exp.end()
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[comet] end failed: {e}", stacklevel=2)
        self.exp = None
