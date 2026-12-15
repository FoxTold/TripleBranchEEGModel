"""Model-agnostic training loop (port of tbconformer/training/trainer.py).

Differences from the original Trainer, all of them to decouple it from
TBConformer:
  * hyper-parameters come from TrainConfig, not TBConformerConfig;
  * the auxiliary-loss weight is read from the MODEL (`model.aux_loss_weight`,
    `model.aux_logits`), so any model can opt into deep supervision and the
    rest simply don't have those attributes;
  * no test loader — the test set is only touched after training, in train.py.
Behaviour (AdamW, ReduceLROnPlateau on val loss, mixup with soft targets,
grad clipping, best.pt on the monitor metric, last.pt at the end) is unchanged.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .metrics import compute_metrics


@dataclass
class TrainConfig:
    n_classes: int = 4
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    n_epochs: int = 500
    early_stop_patience: int = 30
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    monitor_metric: str = "val_loss"     # "val_loss" (min) | "val_kappa" (max)
    lr_patience: int = 25
    lr_factor: float = 0.5
    mixup_alpha: float = 0.4
    min_epochs: int = 0                   # no early stop before this epoch

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


class EEGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, transform=None):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].clone()
        return (self.transform(x) if self.transform is not None else x), self.y[i]


class DeviceLoader:
    """Whole split resident on the device; batches are index gathers.

    Replaces DataLoader(num_workers=0) without the per-sample __getitem__,
    collate and host->device copy. It consumes the global CPU torch RNG exactly
    like DataLoader + RandomSampler (one int64 draw for the iterator base seed,
    then one for the sampler's generator, then randperm), so batch order — and
    therefore results — are bit-identical to the DataLoader path.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                 device: str):
        self.X = torch.from_numpy(X.astype(np.float32)).to(device)
        self.y = torch.from_numpy(y.astype(np.int64)).to(device)
        self.dataset = self.y                      # len(loader.dataset) == n
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y)
        torch.empty((), dtype=torch.int64).random_()          # DataLoader iterator base seed
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
            order = torch.randperm(n, generator=g).to(self.X.device)
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                yield self.X[idx], self.y[idx]
        else:
            for i in range(0, n, self.batch_size):
                yield self.X[i:i + self.batch_size], self.y[i:i + self.batch_size]


def make_loader(X, y, batch_size, shuffle, transform=None, device: str | None = None):
    """DeviceLoader when possible; DataLoader when a per-sample CPU transform
    (AddGaussianNoise) must reproduce its CPU RNG stream."""
    if device is not None and transform is None:
        return DeviceLoader(X, y, batch_size, shuffle, device)
    return DataLoader(EEGDataset(X, y, transform), batch_size=batch_size,
                      shuffle=shuffle, pin_memory=torch.cuda.is_available())


def enable_fast_math() -> None:
    """--fast: TF32 matmuls/convs + cuDNN autotuning (non-deterministic)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class Trainer:
    def __init__(self, cfg: TrainConfig, model: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, device: str = "cpu",
                 checkpoint_dir: str | Path = "checkpoints", log_every: int = 10,
                 epoch_callback=None, amp: bool = False):
        self.cfg = cfg
        # bf16 autocast (no GradScaler needed); off = exact fp32 behaviour
        self.amp = bool(amp) and str(device).startswith("cuda")
        self._best_state = None
        # called as epoch_callback(history_row) after every epoch (e.g. tracking)
        self.epoch_callback = epoch_callback
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.log_every = log_every
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                           weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=cfg.lr_factor,
            patience=cfg.lr_patience, min_lr=1e-6)

        self.history: list[dict] = []
        self.monitor = cfg.monitor_metric
        self._minimize = self.monitor == "val_loss"
        self._best_score = float("inf") if self._minimize else -1.0
        self._best_kappa = -1.0
        self._patience = 0
        self.stopped_epoch = None

    def _train_epoch(self):
        self.model.train()
        # accumulate on the device; one host sync per epoch instead of per batch
        total, preds_all, labels_all = None, [], []
        alpha = self.cfg.mixup_alpha
        aux_w = float(getattr(self.model, "aux_loss_weight", 0.0) or 0.0)

        for x, y in self.train_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            if alpha > 0:
                lam = float(np.random.beta(alpha, alpha))
                idx = torch.randperm(x.size(0), device=self.device)
                x_in = lam * x + (1 - lam) * x[idx]
                y_soft = (lam * F.one_hot(y, self.cfg.n_classes).float()
                          + (1 - lam) * F.one_hot(y[idx], self.cfg.n_classes).float())

                def loss_fn(lg, _t=y_soft):
                    return -(_t * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
            else:
                x_in = x

                def loss_fn(lg, _y=y):
                    return self.criterion(lg, _y)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits = self.model(x_in)
            logits = logits.float()
            loss = loss_fn(logits)
            aux = getattr(self.model, "aux_logits", None)
            if aux and aux_w > 0:
                loss = loss + aux_w * sum(loss_fn(a.float()) for a in aux) / len(aux)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            # same float64 sum of float32 losses as `total += loss.item() * len(y)`
            bl = loss.detach().double() * len(y)
            total = bl if total is None else total + bl
            preds_all.append(logits.detach().argmax(1))
            labels_all.append(y)
        return (float(total) / len(self.train_loader.dataset),
                torch.cat(preds_all).cpu().numpy(), torch.cat(labels_all).cpu().numpy())

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        total, preds_all, labels_all = None, [], []
        for x, y in self.val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits = self.model(x)
            logits = logits.float()
            bl = self.criterion(logits, y).double() * len(y)
            total = bl if total is None else total + bl
            preds_all.append(logits.argmax(1))
            labels_all.append(y)
        m = compute_metrics(torch.cat(labels_all).cpu().numpy(),
                            torch.cat(preds_all).cpu().numpy())
        return {"loss": float(total) / len(self.val_loader.dataset), **m}

    def run(self) -> list[dict]:
        n_epochs = self.cfg.n_epochs
        for epoch in range(1, n_epochs + 1):
            tr_loss, tr_p, tr_y = self._train_epoch()
            tr = compute_metrics(tr_y, tr_p)
            va = self.validate()
            self.scheduler.step(va["loss"])
            lr = self.optimizer.param_groups[0]["lr"]
            self.history.append({
                "epoch": epoch, "lr": lr,
                "train_loss": tr_loss, "train_acc": tr["accuracy"], "train_kap": tr["kappa"],
                "val_loss": va["loss"], "val_acc": va["accuracy"], "val_kap": va["kappa"],
            })
            self._best_kappa = max(self._best_kappa, va["kappa"])
            if self.epoch_callback is not None:
                self.epoch_callback(self.history[-1])

            score = va["loss"] if self._minimize else va["kappa"]
            improved = score < self._best_score if self._minimize else score > self._best_score
            if improved:
                self._best_score, self._patience = score, 0
                # snapshot in (GPU) memory; written to disk once, after training
                self._best_state = self._snapshot()
            else:
                self._patience += 1

            if self.log_every and (epoch == 1 or epoch % self.log_every == 0):
                print(f"[{epoch:>4}/{n_epochs}] lr={lr:.2e} | train loss={tr_loss:.4f} "
                      f"acc={tr['accuracy']:.3f} | val loss={va['loss']:.4f} "
                      f"acc={va['accuracy']:.3f} kappa={va['kappa']:.3f}")

            if (self._patience >= self.cfg.early_stop_patience
                    and epoch >= self.cfg.min_epochs):
                self.stopped_epoch = epoch
                print(f"Early stopping at epoch {epoch} (monitor={self.monitor}, "
                      f"best={self._best_score:.4f}, best val kappa={self._best_kappa:.4f}).")
                break
        if self._best_state is not None:
            torch.save(self._best_state, self.checkpoint_dir / "best.pt")
            self._best_state = None
        self.save_checkpoint("last.pt")
        return self.history

    def _snapshot(self) -> dict:
        """Deep copy of what save_checkpoint() would write at this moment."""
        import copy
        clone = lambda sd: {k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                            for k, v in sd.items()}
        return {"model_state": clone(self.model.state_dict()),
                "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
                "scheduler_state": copy.deepcopy(self.scheduler.state_dict()),
                "history": copy.deepcopy(self.history),
                "best_kappa": self._best_kappa}

    def save_checkpoint(self, name: str) -> None:
        torch.save({"model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "scheduler_state": self.scheduler.state_dict(),
                    "history": self.history,
                    "best_kappa": self._best_kappa},
                   self.checkpoint_dir / name)

    def load_weights(self, name: str) -> None:
        ckpt = torch.load(self.checkpoint_dir / name, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])


# ── Inference ────────────────────────────────────────────────────────────────

TTA_SHIFTS = [-40, -20, 0, 20, 40]   # samples @ 250 Hz


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: str, n_classes: int,
                  batch_size: int, tta: bool = False) -> np.ndarray:
    """Softmax probabilities (N, n_classes); TTA averages time-rolled copies."""
    model.eval()
    Xt = torch.from_numpy(X.astype(np.float32))
    shifts = TTA_SHIFTS if tta else [0]
    probs = torch.zeros(len(Xt), n_classes)
    for s in shifts:
        Xs = torch.roll(Xt, shifts=s, dims=-1) if s else Xt
        for i in range(0, len(Xs), batch_size):
            xb = Xs[i:i + batch_size].to(device)
            probs[i:i + xb.shape[0]] += torch.softmax(model(xb), dim=1).cpu()
    return (probs / len(shifts)).numpy()


def checkpoint_probs(trainer: Trainer, X: np.ndarray, which: str, n_classes: int,
                     batch_size: int, tta: bool) -> np.ndarray:
    """Test probabilities from best.pt, last.pt, or their average ('best_last',
    the original default: a cheap intra-run 2-model ensemble)."""
    names = {"best": ["best.pt"], "last": ["last.pt"], "best_last": ["best.pt", "last.pt"]}[which]
    probs = []
    for n in names:
        if not (trainer.checkpoint_dir / n).exists():
            continue
        trainer.load_weights(n)
        probs.append(predict_proba(trainer.model, X, trainer.device, n_classes, batch_size, tta))
    if not probs:
        raise FileNotFoundError(f"none of {names} in {trainer.checkpoint_dir}")
    return np.mean(probs, axis=0)
