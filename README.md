# TBConformer

A pipeline for motor-imagery EEG (MI-EEG) classification on BCI Competition IV
datasets 2a/2b, built around the TBConformer (Triple Branch Conformer) model. The
steps are independent: each one reads the files written by the previous step and
writes its own, so any step can be run on its own, repeated, or replaced.

```
BCICompetitionIVGDF/*.gdf
     ──preprocess.py──▶ data/preprocessed/2a/A01T.npz …              (1 file / session)
     ──split.py──────▶ data/splits/<protocol>_<n>cls/S01/run_00.npz  (1 file / run)
     ──augment.py────▶ data/splits/…_aug-z5-sr3/S01/run_00.npz       (same format)
     ──train.py──────▶ experiments/<name>/S01/run_00/…  + results.csv, summary.json
       summarize.py    (optional: rebuild the summary)
```

`augment.py` is optional: `train.py` accepts the output folder of either `split.py`
or `augment.py`.

## Installation

Requires Python ≥ 3.10. Tested with Python 3.11.9, torch 2.11 + CUDA 12.8,
numpy 2.3, scipy 1.17, scikit-learn 1.8 and mne 1.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
# 1. PyTorch: pick the build for your machine at https://pytorch.org/get-started/locally/
#    e.g. NVIDIA GPU with CUDA 12.8:
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. everything else
pip install -r requirements.txt
```

Install torch first, because a plain `pip install torch` from PyPI gives a
**CPU-only** build on Windows (on Linux the PyPI build includes CUDA). If you skip
step 1, step 2 installs that default build. Check the result with
`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`:
for GPU training the version should end in `+cu…` and the second value should be
`True`.

The data is included in `BCICompetitionIVGDF/`: the original `.gdf` files of
BCI Competition IV 2a and 2b, plus the session-E true labels in
`BCICompetitionIVGDF/labels/`. To read data from somewhere else, pass
`preprocess.py --data_dir ... --labels_dir ...`.

Run all commands from the repository root.

## Example training run

```bash
python scripts/run_example.py               # S01, cross-session, 50 epochs: ~1 min on a GPU
python scripts/run_example.py --model eegnet
python scripts/run_example.py --full        # all 9 subjects, 500 epochs
```

[scripts/run_example.py](scripts/run_example.py) runs
`preprocess → split → augment → train` in order and prints the full command before
each step. Output goes to `data/example/` and `experiments/example/`. Options:
`--subjects`, `--protocol`, `--n_classes`, `--n_runs`, `--epochs`, `--model`,
`--no_augment`, `--device`.

## Quick start

The default experiment is cross-session T→E, 4 classes, 9 subjects, TBConformer:

```bash
python preprocess.py
python split.py
python augment.py --in_dir data/splits/cross_session_4cls
python train.py --device cuda --data_dir data/splits/cross_session_4cls_aug-z5-sr3
```

Another example uses the chronological protocol with 2 classes and 2 runs:

```bash
python split.py   --protocol chronological --n_classes 2 --n_runs 2
python augment.py --in_dir data/splits/chronological_2cls
python train.py   --device cuda --data_dir data/splits/chronological_2cls_aug-z5-sr3 \
    --branches spatial temporal frequency --no_ensemble
```

To check that the environment works, run 1 subject for a few epochs without
augmentation:

```bash
python preprocess.py --subjects 1
python split.py --subjects 1 --out_dir data/splits/smoke
python train.py --data_dir data/splits/smoke --epochs 3 --out_dir experiments/smoke
```

Steps 1–3 are deterministic and run on the CPU. Run them once, then train as many
models as you like on the same data.

## Data format

Every step writes uncompressed `.npz` files. Each file holds plain NumPy arrays plus a
`meta` entry, which is a JSON string. Nothing is pickled, so the files open with
`np.load(..., allow_pickle=False)`. In Python, read them with
`eegpipe.io.load_npz(path) -> (arrays, meta)`.

### 1. `preprocessed`: one file per session (`A01T.npz`)

| key        | dtype / shape              | meaning                                                  |
|------------|----------------------------|----------------------------------------------------------|
| `X`        | float32 `(n, C, 1000)`     | after 4–40 Hz band-pass → Euclidean Alignment → per-trial normalisation |
| `y`        | int64 `(n,)`               | 0..3 = L/R/F/T, `-1` = label unknown                     |
| `artifact` | bool `(n,)`                | trial marked with GDF event 1023 (expert-rejected)       |
| `meta`     | JSON                       | dataset, subject, session, fs, ch_names, history         |

The file keeps every class and every trial. Step 2 selects the classes and makes
the split.

### 2./3. `split` / `augmented`: one file per subject and run (`S01/run_00.npz`)

| key                          | meaning                                                         |
|------------------------------|-----------------------------------------------------------------|
| `X_train, y_train`           | training set (larger after `augment.py`)                        |
| `X_val, y_val`               | early-stopping set, never augmented                             |
| `X_test, y_test`             | held-out test set, never augmented                              |
| `id_train, id_val, id_test`  | trial id `"A01T:017"` (source file : index); augmented copies get a suffix such as `:zhang3` or `sr:L` |
| `aug_kind` (`augmented` only)| 0 = original, 1 = Zhang, 2 = S&R                                |
| `meta`                       | protocol, n_classes, **seed**, train/test tags, `test_id` (hash of the test set), history |

What a "run" means:
- `cross_session`, `single_session`, `pooled_session`, `chronological`: all
  `--n_runs` runs share **the same** test set and differ only in their seed and
  validation slice, so they can be ensembled.
- `cv` and `single_session --n_folds K`: one run per fold.

`split.py` fixes the seed of every run and stores it in `meta["seed"]`. `augment.py`
and `train.py` reuse that seed. Without `--seed`, a random seed is drawn for each run
and recorded in `meta["seed"]` as well.

`meta["history"]` is a list of `{step, params, created}` records. Every step appends
its own record, so each file shows how it was produced.

### 4. `train.py` output: `experiments/<name>/`

```
config.json                     CLI arguments, TrainConfig, model_args, data manifest
S01/run_00/best.pt, last.pt     checkpoints
S01/run_00/history.csv          epoch, lr, train/val loss, accuracy, kappa
S01/run_00/predictions.npz      probs (n_test, K), y_true, y_pred, id_test
S01/run_00/metrics.json         accuracy, kappa, per-class accuracy, confusion matrix, seed, model, data provenance
results.csv                     per run + per-subject mean/std/best/ensemble + overall mean/std/best-mean
confusion_matrices.npz / .csv   integer count matrices (keys s01_run0, s01_ensemble)
summary.json                    mean/std accuracy and kappa, best-mean, per-subject results
```

Runs that already have a `metrics.json` are skipped. This lets you resume an
interrupted training, or train subjects in parallel into one `--out_dir`
(`--subjects 1 2`, `--subjects 3 4`, …) and run `summarize.py` at the end. Pass
`--overwrite` to retrain.

Runs are ensembled (softmax averaging) only when they share the same `test_id`.
CV folds are never combined.

## Experiment tracking (Comet)

`train.py --tracker comet` sends every experiment to [Comet](https://www.comet.com).
The local files in `experiments/` are still written and stay the source of truth;
a Comet error only prints a warning and never stops training.

One `train.py` call = **one Comet experiment**, however many subjects and runs
it trains. Its name is `--exp_name` (default: the output folder name), so in the
Comet project table every row is one model/configuration.

| Metric | Meaning |
|---|---|
| `results/acc_mean`, `results/acc_std`, `results/kappa_mean`, `results/kappa_std` | headline, over subjects: the columns to compare models by |
| `results/S01_acc`, `results/S01_kappa`, ... | final result per subject (ensemble of its runs, as in `summary.json`) |
| `results/acc_by_subject`, `results/kappa_by_subject` | the same numbers with step = subject number: one "accuracy vs subject" chart |
| `S01/train_loss`, `S01/val_loss`, `S01/val_acc`, `S01/val_kappa`, `S01/lr`, ... | per-epoch curves (`S01_r0`, `S01_r1`, ... when a subject has several runs) |
| `S01/test_acc`, `S01/test_kappa`, `S01/epochs` | logged as soon as that run finishes |

Also logged: parameters `model.*`, `train.*`, `data.*`, `eval.*`; the data table
`results_per_subject.csv` (acc, kappa, per-class accuracy, mean/std); a confusion
matrix per subject and one for all subjects; `config.json`, `summary.json`,
`results.csv` and the data manifest. Comet also records the git commit, the
**uncommitted diff**, the installed packages and the GPU automatically. Results
come from `summary.json`, so subjects trained in an earlier, interrupted call
are included as well.

```bash
pip install comet_ml
comet login                    # once: paste the API key (saved to ~/.comet.config)

python train.py --data_dir data/splits/cross_session_4cls --model eegnet \
    --tracker comet \
    --exp_name baseline_eegnet --tags baseline --note "EEGNet, default params"
```

| Option | Meaning |
|---|---|
| `--tracker none\|comet` | default `$EEGPIPE_TRACKER`, else `none` |
| `--exp_name` | experiment name (default: output folder name) |
| `--tags`, `--note` | extra tags / free-text description |
| `--comet_project`, `--comet_workspace` | default `$COMET_PROJECT_NAME` / `$COMET_WORKSPACE`, then `~/.comet.config`, else `triplebrancheegmodel` / `foxtold` ([project](https://www.comet.com/foxtold/triplebrancheegmodel)) |
| `--comet_offline` | no network: writes `<out_dir>/comet_offline/*.zip`, send later with `comet upload <file>.zip` |
| `--comet_log_ckpt` | also upload the checkpoints |

`export EEGPIPE_TRACKER=comet` turns tracking on for every `train.py` call,
including the ones made by `scripts/run_example.py`.

## Using your own model

`--model` accepts three forms:

| form                  | example                                               |
|-----------------------|-------------------------------------------------------|
| built-in name         | `tbconformer` (default), `eegnet`, `shallowconvnet`   |
| importable module     | `braindecode.models:EEGNetv4`                         |
| `.py` file            | `my_models/net.py:MyNet`                              |

The model must be an `nn.Module` whose `forward(x)` takes `x` of shape `(B, C, T)` and
returns logits `(B, n_classes)` without a softmax. The data shape is passed under
whichever names the constructor signature uses:
`n_channels | n_chans | in_chans`, `n_times | input_window_samples`,
`n_classes | n_outputs | num_classes`, `fs | sfreq`. This means braindecode models
work without an adapter. Pass any other constructor argument as
`--model_arg KEY=VALUE`. The option can be repeated, and values are parsed as
numbers, booleans, lists (`a,b`) or strings.

```bash
python train.py --data_dir ... --model eegnet --model_arg F1=8 dropout=0.25
python train.py --data_dir ... --model my_models/net.py:MyNet --model_arg hidden=32
```

A model can optionally expose `aux_loss_weight` and `aux_logits`. The Trainer then
adds the auxiliary loss, as it does for TBConformer.

The TBConformer code itself is in [eegpipe/models/tbconformer/](eegpipe/models/tbconformer/),
and its default hyper-parameters are in `config.py` there. For `tbconformer`,
`--model_arg` accepts every `TBConformerConfig` field, for example
`--model_arg fusion_impl=gated use_csp_filter=true`. `--branches` is a shortcut for the
three branch switches. Training fields (`lr`, `batch_size`, …) are rejected with a
message to pass them to `train.py` directly.

## Mapping from the original single-script pipeline

| `train_within_session.py` flag                            | now                                     |
|-----------------------------------------------------------|-----------------------------------------|
| `--dataset --data_dir --labels_dir`                       | `preprocess.py`                         |
| `--no_bandpass --no_align --ea_clip --norm_mode`          | `preprocess.py`                         |
| `--protocol --n_classes --subjects --n_runs --seed`       | `split.py`                              |
| `--val_ratio --test_ratio --chrono_* --cv_* --n_folds --drop_artifacts` | `split.py`                |
| `--zhang_factor --zhang_cutoff --sr_factor --sr_segments` | `augment.py`                            |
| `--epochs --patience --lr --batch_size --monitor`         | `train.py`                              |
| `--mixup_alpha --gauss_std` (online augmentation)         | `train.py`                              |
| `--tta --no_ensemble --device`                            | `train.py`                              |
| `--ckpt_dir`                                              | `train.py --out_dir`                    |
| `--branches`                                              | `train.py --branches`                   |
| `--fusion_impl X`                                         | `--model_arg fusion_impl=X`             |
| `--temporal_impl X` / `--spatial_impl X`                  | `--model_arg t_impl=X` / `s_impl=X`     |
| `--use_csp` / `--csp_dim N`                               | `--model_arg use_csp_filter=true` / `s_csp_dim=N` |
| `--freq_transformer` / `--f_depth` / `--f_tokens`         | `--model_arg f_use_transformer=true` / `f_depth=` / `f_n_tokens=` |
| `--aux_loss W` / `--branch_dropout P`                     | `--model_arg aux_loss_weight=W` / `branch_dropout=P` |
| `--zhang_before_split`                                    | **removed** (a deliberately leaky experiment) |

With the same `--seed`, this pipeline selects the same trials, produces the same
augmented data and reaches the same results as the original script. This was checked
on subject S01: the arrays are bit-identical and the accuracy matches. Per-epoch losses
differ by about 1e-6, which is the same as the difference between two GPU runs of the
original script.

## Notes

- **Disk space.** The default augmentation (Zhang ×5, S&R ×3) makes the training set
  about 24 times larger: ~200 MB per run for 2-class chronological, ~0.5 GB per run for
  4-class cross-session. You can delete the augmented folder after training, because
  `augment.py` recreates it exactly from the split and its seed.
- **RNG.** `augment.py` saves the NumPy RNG state after augmentation
  (`meta["np_rng_after_augment"]`), and `train.py` restores it, so the mixup draws
  match the original single-process script. `train.py --seed N` overrides the seed
  and skips this restore.
- **Euclidean Alignment.** EA defaults to `--ea_clip relative` (floor = 1e-12 x the
  largest eigenvalue), i.e. EA as defined. The old default, `--ea_clip absolute`,
  used a fixed 1e-10 floor; the GDF data is in volts, so it clipped 21 of 22
  eigenvalues and EA did not actually whiten. Data made before the fix (`data/pre`,
  `cs4`, `cs4_aug`) used the old setting; pass `--ea_clip absolute` to reproduce it.

## Repository layout

```
preprocess.py  split.py  augment.py  train.py  summarize.py     # CLI scripts
scripts/run_example.py   example run of the whole pipeline
eegpipe/
  io.py             .npz + meta format, paths
  gdf.py            epoch extraction from GDF (no processing)
  preprocessing.py  bandpass, euclidean_align, normalize_trials
  splits.py         protocols: folds, validation slicing
  augmentation.py   zhang_augment, segment_recombine, AddGaussianNoise
  training.py       TrainConfig, model-agnostic Trainer, predict_proba / TTA
  metrics.py, summary.py
  tracking.py       optional Comet experiment tracking (train.py --tracker comet)
  models/
    registry.py     --model / --model_arg → nn.Module
    eegnet.py, shallowconvnet.py
    tbconformer/    TBConformer model + TBConformerConfig
BCICompetitionIVGDF/  raw data: A0nT/E.gdf (2a), B0nrr{T,E}.gdf (2b), labels/*.mat
data/, experiments/   created by the scripts (git-ignored)
```
