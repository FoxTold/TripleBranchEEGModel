"""Resolve ``--model`` into a torch module.

Model contract (what train.py expects from ANY model)
-----------------------------------------------------
    input   float32 tensor (batch, n_channels, n_times)
    output  logits (batch, n_classes)   — no softmax
    optional attributes, used by the Trainer if present:
        aux_loss_weight: float
        aux_logits: list[Tensor] | None   (set on each training forward pass)

``--model`` accepts three forms
-------------------------------
    tbconformer | eegnet | shallowconvnet       built-in name (see BUILTIN)
    package.module:ClassOrFactory               anything importable,
                                                e.g. braindecode.models:EEGNetv4
    path/to/file.py:ClassOrFactory              a local file, no package needed

The target is called with keyword arguments only. The data shape is passed
under whichever names its signature uses:
    n_channels | n_chans | in_chans | C          <- channels
    n_times    | input_window_samples | T        <- samples per trial
    n_classes  | n_outputs | num_classes         <- classes
    fs         | sfreq                           <- sampling rate
(names the signature does not have are skipped, unless it takes **kwargs),
plus every ``--model_arg KEY=VALUE`` given on the command line.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
from pathlib import Path

import torch.nn as nn

SHAPE_ALIASES = {
    "n_channels": ("n_channels", "n_chans", "in_chans", "C"),
    "n_times":    ("n_times", "input_window_samples", "T"),
    "n_classes":  ("n_classes", "n_outputs", "num_classes"),
    "fs":         ("fs", "sfreq"),
}

# TBConformerConfig fields that are TRAINING settings; setting them through
# --model_arg would silently do nothing (train.py owns them).
_TB_TRAINING_FIELDS = {
    "batch_size", "lr", "weight_decay", "n_epochs", "early_stop_patience",
    "label_smoothing", "grad_clip", "monitor_metric", "lr_patience", "lr_factor",
    "mixup_alpha", "zhang_augment_factor", "zhang_cutoff",
}


def build_tbconformer(n_channels: int, n_times: int, n_classes: int, fs: int = 250,
                      branches: list[str] | None = None, **cfg_overrides) -> nn.Module:
    """TBConformer from data shape + any TBConformerConfig field.

    ``branches`` is a shortcut for the three use_*_branch flags, e.g.
    ['temporal', 'spatial'].
    """
    from .tbconformer import TBConformer, TBConformerConfig
    cfg = TBConformerConfig(n_channels=n_channels, n_times=n_times,
                            n_classes=n_classes, fs=fs)
    cfg.s_csp_dim = n_channels              # original default: csp_dim = n_channels
    for k, v in cfg_overrides.items():
        if k in _TB_TRAINING_FIELDS:
            raise ValueError(f"'{k}' is a training setting - pass it to train.py "
                             f"directly, not via --model_arg")
        if not hasattr(cfg, k):
            raise ValueError(f"TBConformerConfig has no field '{k}'")
        setattr(cfg, k, v)
    if branches:
        bad = set(branches) - {"temporal", "spatial", "frequency"}
        if bad:
            raise ValueError(f"unknown branches {sorted(bad)}")
        cfg.use_temporal_branch = "temporal" in branches
        cfg.use_spatial_branch = "spatial" in branches
        cfg.use_freq_branch = "frequency" in branches
    return TBConformer(cfg)


# name -> "module:attr" (resolved lazily, so the signature of the real class
# is inspected and only the shape arguments it accepts are passed)
BUILTIN = {
    "tbconformer": "eegpipe.models.registry:build_tbconformer",
    "eegnet": "eegpipe.models.eegnet:EEGNet",
    "shallowconvnet": "eegpipe.models.shallowconvnet:ShallowConvNet",
}


def resolve(spec: str):
    """Return the callable a ``--model`` spec points to."""
    spec = BUILTIN.get(spec.lower(), spec)
    if ":" not in spec:
        raise ValueError(f"--model {spec!r}: expected one of {sorted(BUILTIN)}, "
                         f"'module.path:Name' or 'file.py:Name'")
    target, name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        mod_spec = importlib.util.spec_from_file_location(f"user_model_{path.stem}", path)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if not hasattr(module, name):
        raise AttributeError(f"{target} has no attribute {name!r}")
    return getattr(module, name)


def build_model(spec: str, n_channels: int, n_times: int, n_classes: int, fs: int,
                model_args: dict | None = None) -> nn.Module:
    fn = resolve(spec)
    shape = {"n_channels": n_channels, "n_times": n_times, "n_classes": n_classes, "fs": fs}
    kwargs = dict(model_args or {})

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    takes_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    for canon, aliases in SHAPE_ALIASES.items():
        name = next((a for a in aliases if a in params), None)
        if name is None and takes_var_kw:
            name = canon
        if name is not None and name not in kwargs:
            kwargs[name] = shape[canon]

    model = fn(**kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"--model {spec} returned {type(model).__name__}, not nn.Module")
    return model


def parse_model_args(items: list[str] | None) -> dict:
    """['depth=3', 'branches=[\"temporal\"]', 'act=elu'] -> dict.

    Values go through ast.literal_eval (numbers, bools, lists, None); 'true' /
    'false' / 'none' in any case work too; anything else stays a string.
    Lists can also be written without brackets: branches=temporal,spatial.
    """
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--model_arg {item!r}: expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k.strip()] = _parse_value(v.strip())
    return out


def _parse_value(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low == "none":
        return None
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        pass
    if "," in v:
        return [_parse_value(p.strip()) for p in v.split(",")]
    return v
