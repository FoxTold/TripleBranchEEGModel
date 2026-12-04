# TBConformer

Pipeline do klasyfikacji wyobrażenia ruchu (MI-EEG) na zbiorze BCI Competition IV 2a/2b
z modelem TBConformer (Triple Branch Conformer). Kroki są niezależne: każdy czyta
pliki zapisane przez poprzedni krok i zapisuje własne, więc każdy można uruchomić
osobno, powtórzyć albo zastąpić innym.

```
BCICompetitionIVGDF/*.gdf
     ──preprocess.py──▶ data/preprocessed/2a/A01T.npz …        (1 plik / sesja)
     ──split.py──────▶ data/splits/<protokół>_<n>cls/S01/run_00.npz  (1 plik / run)
     ──augment.py────▶ data/splits/…_aug-z5-sr3/S01/run_00.npz       (ten sam format)
     ──train.py──────▶ experiments/<nazwa>/S01/run_00/…  + results.csv, summary.json
       summarize.py    (opcjonalnie: ponowne przeliczenie podsumowania)
```

`augment.py` można pominąć: `train.py` przyjmuje folder z `split.py` albo z `augment.py`.

## Instalacja

Wymagany Python ≥ 3.10 (testowane na 3.11.9 z torch 2.11 + CUDA 12.8, numpy 2.3,
scipy 1.17, scikit-learn 1.8, mne 1.12).

```bash
python -m venv .venv
.venv\Scriptsctivate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# GPU: najpierw torch z właściwym CUDA, np.
# pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Dane (oryginalne pliki `.gdf` z BCI Competition IV 2a i 2b oraz etykiety sesji E
w `BCICompetitionIVGDF/labels/`) są w repozytorium. Inną lokalizację podaje się
przez `preprocess.py --data_dir ... --labels_dir ...`.

Wszystkie polecenia uruchamia się z katalogu głównego repozytorium.

## Przykładowy trening

```bash
python scripts/run_example.py               # S01, cross-session, 50 epok: ~1 min na GPU
python scripts/run_example.py --model eegnet
python scripts/run_example.py --full        # 9 badanych, 500 epok
```

[scripts/run_example.py](scripts/run_example.py) uruchamia po kolei
`preprocess → split → augment → train` i przed każdym krokiem wypisuje pełne polecenie.
Wyniki trafiają do `data/example/` i `experiments/example/`. Opcje: `--subjects`,
`--protocol`, `--n_classes`, `--n_runs`, `--epochs`, `--model`, `--no_augment`.

## Szybki start

Domyślny eksperyment: cross-session T→E, 4 klasy, 9 badanych, TBConformer.

```bash
python preprocess.py
python split.py
python augment.py --in_dir data/splits/cross_session_4cls
python train.py --device cuda --data_dir data/splits/cross_session_4cls_aug-z5-sr3
```

Inny przykład: protokół chronologiczny, 2 klasy, 2 runy.

```bash
python split.py   --protocol chronological --n_classes 2 --n_runs 2
python augment.py --in_dir data/splits/chronological_2cls
python train.py   --device cuda --data_dir data/splits/chronological_2cls_aug-z5-sr3     --branches spatial temporal frequency --no_ensemble
```

Szybki test działania środowiska (1 badany, kilka epok, bez augmentacji):

```bash
python preprocess.py --subjects 1
python split.py --subjects 1 --out_dir data/splits/smoke
python train.py --data_dir data/splits/smoke --epochs 3 --out_dir experiments/smoke
```

Kroki 1–3 są deterministyczne i działają na CPU. Wystarczy je uruchomić raz, a potem
można wiele razy trenować różne modele na tych samych danych.

## Format danych

Wszystkie kroki zapisują nieskompresowane pliki `.npz`: same tablice NumPy oraz wpis
`meta` w formacie JSON. Nic nie jest picklowane, więc pliki otwiera
`np.load(..., allow_pickle=False)`. Do odczytu służy `eegpipe.io.load_npz(path) -> (arrays, meta)`.

### 1. `preprocessed`: jeden plik na sesję (`A01T.npz`)

| klucz      | typ / kształt              | znaczenie                                          |
|------------|----------------------------|----------------------------------------------------|
| `X`        | float32 `(n, C, 1000)`     | po band-pass 4–40 Hz → EA → normalizacji per-trial |
| `y`        | int64 `(n,)`               | 0..3 = L/R/F/T, `-1` = etykieta nieznana           |
| `artifact` | bool `(n,)`                | próba oznaczona w GDF eventem 1023                 |
| `meta`     | JSON                       | dataset, subject, session, fs, ch_names, history   |

Plik zawiera wszystkie klasy i wszystkie próby. Wybór klas i podział należą do kroku 2.

### 2./3. `split` / `augmented`: jeden plik na badanego i run (`S01/run_00.npz`)

| klucz                                      | znaczenie                                              |
|--------------------------------------------|--------------------------------------------------------|
| `X_train, y_train`                         | zbiór uczący (po `augment.py` powiększony)             |
| `X_val, y_val`                             | early stopping, nigdy nie augmentowany                 |
| `X_test, y_test`                           | zbiór testowy, nigdy nie augmentowany                  |
| `id_train, id_val, id_test`                | id próby `"A01T:017"` (plik źródłowy : indeks); kopie mają sufiks `:zhang3`, `sr:L` |
| `aug_kind` (tylko `augmented`)             | 0 = oryginał, 1 = Zhang, 2 = S&R                       |
| `meta`                                     | protocol, n_classes, **seed**, train/test tag, `test_id` (hash zbioru testowego), history |

Co oznacza „run”:
- `cross_session`, `single_session`, `pooled_session`, `chronological`: `--n_runs` runów
  korzysta z **tego samego** zbioru testowego. Różnią się seedem i wycinkiem walidacyjnym,
  dlatego można je ensemblować.
- `cv` oraz `single_session --n_folds K`: jeden run na fold.

Seed każdego runu ustala `split.py` i zapisuje go w `meta["seed"]`. `augment.py` i
`train.py` używają tego samego seeda. Bez `--seed` losowany jest nowy seed, jak w
oryginale, i on też trafia do `meta["seed"]`.

`meta["history"]` to lista wpisów `{step, params, created}`. Każdy krok dopisuje swój
wpis, więc z pliku da się odczytać, jak powstał.

### 4. Wyniki `train.py`: `experiments/<nazwa>/`

```
config.json                     argumenty CLI, TrainConfig, model_args, manifest danych
S01/run_00/best.pt, last.pt     checkpointy
S01/run_00/history.csv          epoch, lr, train/val loss, acc, kappa
S01/run_00/predictions.npz      probs (n_test, K), y_true, y_pred, id_test
S01/run_00/metrics.json         acc, kappa, per-class, confusion matrix, seed, model, pochodzenie danych
results.csv                     ten sam układ co stary within_session_results.csv
confusion_matrices.npz / .csv   jak wcześniej (s01_run0, s01_ensemble)
summary.json                    mean/std acc i kappa, best-mean, per-subject
```

Run, który ma już `metrics.json`, jest pomijany. Dzięki temu można wznowić przerwany
trening albo trenować badanych równolegle do jednego `--out_dir` (`--subjects 1 2`,
`--subjects 3 4`, …) i na końcu uruchomić `summarize.py`. Flaga `--overwrite` wymusza
ponowny trening.

Runy są ensemblowane (uśrednianie softmaxu) tylko wtedy, gdy mają ten sam `test_id`.
Foldów CV nigdy się nie łączy.

## Własny model

`--model` przyjmuje:

| forma                         | przykład                                      |
|-------------------------------|-----------------------------------------------|
| nazwa wbudowana               | `tbconformer` (domyślnie), `eegnet`, `shallowconvnet` |
| moduł do zaimportowania       | `braindecode.models:EEGNetv4`                 |
| plik `.py`                    | `moje_modele/net.py:MojaSiec`                 |

Wymagania wobec modelu: `nn.Module` z `forward(x)`, gdzie `x` ma kształt `(B, C, T)`,
a wynik to logity `(B, n_classes)` bez softmaxu. Kształt danych jest przekazywany pod
nazwami, które występują w sygnaturze konstruktora:
`n_channels | n_chans | in_chans`, `n_times | input_window_samples`,
`n_classes | n_outputs | num_classes`, `fs | sfreq`. Dlatego modele z braindecode
działają bez adaptera. Pozostałe argumenty podaje się jako
`--model_arg KLUCZ=WARTOŚĆ`. Opcję można powtarzać, wartości są parsowane jako
liczby, bool, listy (`a,b`) lub napisy.

```powershell
python train.py --data_dir ... --model eegnet --model_arg F1=8 dropout=0.25
python train.py --data_dir ... --model moje/net.py:MojaSiec --model_arg hidden=32
```

Model może opcjonalnie mieć atrybuty `aux_loss_weight` i `aux_logits`. Wtedy Trainer
dolicza auxiliary loss, tak jak robi to TBConformer.

## Odpowiedniki flag dawnego `train_within_session.py`

| stara flaga `train_within_session.py`                     | teraz                                   |
|-----------------------------------------------------------|-----------------------------------------|
| `--dataset --data_dir --labels_dir`                       | `preprocess.py`                         |
| `--no_bandpass --no_align --ea_clip --norm_mode`          | `preprocess.py`                         |
| `--protocol --n_classes --subjects --n_runs --seed`       | `split.py`                              |
| `--val_ratio --test_ratio --chrono_* --cv_* --n_folds --drop_artifacts` | `split.py`                |
| `--zhang_factor --zhang_cutoff --sr_factor --sr_segments` | `augment.py`                            |
| `--epochs --patience --lr --batch_size --monitor`         | `train.py`                              |
| `--mixup_alpha --gauss_std` (augmentacja online)          | `train.py`                              |
| `--tta --no_ensemble --device`                            | `train.py`                              |
| `--ckpt_dir`                                              | `train.py --out_dir`                    |
| `--branches`                                              | `train.py --branches`                   |
| `--fusion_impl X`                                         | `--model_arg fusion_impl=X`             |
| `--temporal_impl X` / `--spatial_impl X`                  | `--model_arg t_impl=X` / `s_impl=X`     |
| `--use_csp` / `--csp_dim N`                               | `--model_arg use_csp_filter=true` / `s_csp_dim=N` |
| `--freq_transformer` / `--f_depth` / `--f_tokens`         | `--model_arg f_use_transformer=true` / `f_depth=` / `f_n_tokens=` |
| `--aux_loss W` / `--branch_dropout P`                     | `--model_arg aux_loss_weight=W` / `branch_dropout=P` |
| `--zhang_before_split`                                    | **usunięte** (celowo przeciekający eksperyment) |

Dla `tbconformer` `--model_arg` przyjmuje każde pole `TBConformerConfig`. Pola
treningowe (`lr`, `batch_size`, …) są odrzucane z komunikatem, że należy je podać
bezpośrednio do `train.py`.

## Uwagi

- **Miejsce na dysku.** Domyślna augmentacja (Zhang ×5, S&R ×3) powiększa zbiór uczący
  około 24 razy: ~200 MB na run dla 2 klas chronological, ~0,5 GB na run dla 4 klas
  cross-session. Folder `augmented` można usunąć po treningu, bo jest w pełni
  odtwarzalny z `split` i seeda.
- **RNG.** `augment.py` zapisuje stan RNG NumPy po augmentacji
  (`meta["np_rng_after_augment"]`), a `train.py` go odtwarza. Losowania mixupu są wtedy
  takie same jak w jednoprocesowym oryginale. `train.py --seed N` nadpisuje seed i
  pomija ten krok.
- Domyślnie EA używa `--ea_clip absolute`, jak oryginał (zob. notatkę o bugu w EA).
  W ten sposób wcześniejsze wyniki da się odtworzyć.

## Struktura

```
preprocess.py  split.py  augment.py  train.py  summarize.py     # skrypty CLI
scripts/run_example.py   przykładowy trening całego pipeline'u
eegpipe/
  io.py             format .npz + meta, ścieżki
  gdf.py            ekstrakcja epok z GDF (bez przetwarzania)
  preprocessing.py  bandpass, euclidean_align, normalize_trials
  splits.py         protokoły: foldy, wycinanie val
  augmentation.py   zhang_augment, segment_recombine, AddGaussianNoise
  training.py       TrainConfig, Trainer (niezależny od modelu), predict_proba / TTA
  metrics.py, summary.py
  models/
    registry.py     --model / --model_arg → nn.Module
    eegnet.py, shallowconvnet.py
    tbconformer/    model TBConformer + TBConformerConfig
BCICompetitionIVGDF/  surowe dane: A0nT/E.gdf (2a), B0nrr{T,E}.gdf (2b), labels/*.mat
data/, experiments/   tworzone przez skrypty (w .gitignore)
```
