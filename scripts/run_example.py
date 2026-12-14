"""Example run of the whole pipeline: preprocess -> split -> augment -> train.

Each step is a separate script; this file only calls them one after another
and prints every command before running it, so the output doubles as a
how-to for running the steps by hand.

Defaults are a short demo (subject 1, cross-session T->E, 4 classes, 1 run,
50 epochs, fixed seed), a few minutes on a GPU. Everything goes to
data/example/ and experiments/example/; the GDF data must be in
BCICompetitionIVGDF/.

    python scripts/run_example.py                          # short demo
    python scripts/run_example.py --subjects 1 2 3 --epochs 500
    python scripts/run_example.py --model eegnet           # another model, same data
    python scripts/run_example.py --no_augment             # skip the augmentation step
    python scripts/run_example.py --full                   # 9 subjects, 500 epochs (long)

Steps already done are skipped by the scripts themselves, so a second run
with another --model reuses the preprocessed / split / augmented data.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subjects", type=int, nargs="+", default=[1])
    p.add_argument("--protocol", default="cross_session",
                   choices=["cross_session", "single_session", "pooled_session",
                            "chronological", "cv"])
    p.add_argument("--n_classes", type=int, default=4)
    p.add_argument("--n_runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--model", default="tbconformer",
                   help="tbconformer | eegnet | shallowconvnet | module:Class | file.py:Class")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--no_augment", action="store_true", help="train on the plain split")
    p.add_argument("--full", action="store_true",
                   help="all 9 subjects and 500 epochs (overrides --subjects/--epochs)")
    return p.parse_args()


def run(step: str, args: list[str]) -> None:
    cmd = [sys.executable, str(ROOT / step)] + [str(a) for a in args]
    pretty = " ".join(["python", step] + [str(a) for a in args])
    print(f"\n{'#' * 70}\n# {pretty}\n{'#' * 70}", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        sys.exit(f"\n{step} failed (exit code {res.returncode})")
    print(f"# {step} finished in {time.time() - t0:.0f} s", flush=True)


def main():
    a = parse_args()
    if a.full:
        a.subjects, a.epochs = list(range(1, 10)), 500
    subj = [str(s) for s in a.subjects]

    name = f"{a.protocol}_{a.n_classes}cls"
    pre = Path("data/example/preprocessed")
    split = Path(f"data/example/splits/{name}")
    aug = Path(f"data/example/splits/{name}_aug")
    train_in = split if a.no_augment else aug
    model_tag = a.model.split(":")[-1].split("/")[-1].split("\\")[-1]
    out = Path(f"experiments/example/{train_in.name}__{model_tag}")

    run("preprocess.py", ["--subjects", *subj, "--out_dir", pre])
    run("split.py", ["--in_dir", pre, "--subjects", *subj, "--protocol", a.protocol,
                     "--n_classes", a.n_classes, "--n_runs", a.n_runs,
                     "--seed", a.seed, "--out_dir", split])
    if not a.no_augment:
        run("augment.py", ["--in_dir", split, "--subjects", *subj, "--out_dir", aug])
    train_args = ["--data_dir", train_in, "--subjects", *subj, "--model", a.model,
                  "--epochs", a.epochs, "--out_dir", out]
    if a.device:
        train_args += ["--device", a.device]
    run("train.py", train_args)

    print(f"\nDone. Results: {ROOT / out}\n"
          f"  results.csv, summary.json, confusion_matrices.csv, S??/run_??/history.csv")


if __name__ == "__main__":
    main()
