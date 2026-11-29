# Temporal-context datasets

One dataset per model family. In each, everything is the same as the original HAPT setup and **only the window
length varies**. Every file was reloaded and checked after writing, and both pipelines were independently reviewed.

| Folder | Files | For |
|---|---|---|
| `traditional_ml_561/` | `features561_{W}s_{train,test}.csv`, W = 1.28 / 2.56 / 5.12 / 7.68; `feature_spec_561.csv`; `manifest.json` | LogReg, SVM, RF, ... |
| `convgru/` | `nn_{W}s_{train_dense,train_anchors,test_anchors}.npz`, W = 1.28 / 2.56 / 5.12 / 7.68 (same windows as traditional ML) | ConvGRU / any NN |
| `convgru_causal/` | same files, but built from the **same signals as `traditional_ml_561/`** (20 channels) | ConvGRU, strict comparison with traditional ML |
| [`dataset_code/`](dataset_code) | the code that made all three, plus tests and reports (in git, as are all three datasets) | reproducibility |

## Shared by both

- **Rows:** the official HAPT windows in the official order. **Train:** 21 people, 7,767 rows (same rows as
  `hapt_train.csv`). **Test:** 9 people, 3,162 rows (same as `X_test.txt`). Labels and subjects checked row by row.
- **Window:** W seconds around each official window's centre. 2.56 s is the official window.
- **Folds:** use the `fold` column (the 5 subject folds used since Phase 1), not `GroupKFold`: subjects 21 and 25
  both have 434 rows, and sklearn versions split that tie differently. Test files have `fold = -1`.
- **Scale inside each fold** (fit the scaler on the training folds only). **Test set:** touch it once, at the end.
- **Metrics:** macro-F1 and macro recall over 12 classes, plus basic (first 6) and transition (last 6) macro-F1,
  via the shared `scores()` in `dataset_code/window_features.py`. It takes activity names or ids 1-12 and raises on
  anything else (0-11 from a LabelEncoder would otherwise silently score basic/transition F1 as 0).

## Traditional ML: the 561 features at every window (`traditional_ml_561/`)

- **What:** the dataset's own documented 561-feature recipe (`features_info.txt`), recomputed from the raw
  recordings at 1.28 / 2.56 / 5.12 / 7.68 s. Same code and settings at every window; only the window length changes.
- **How close to the official 561 (at 2.56 s):** a model trained on ours scores like one trained on the official
  file, though slightly lower (LogReg C=0.1 balanced, 5-fold CV macro recall 0.840 vs 0.851; transitions 0.740 vs 0.771). Per feature: 323 near-identical, 140 close, 82 rough, 16 off.
  Per-feature numbers: `feature_spec_561.csv`. Conventions and caveats: `dataset_code/561/REPORT.md`.
- **Baseline = our recreated 2.56 s file** (same pipeline as the other windows). The official 561 is a reference only.
- ⚠️ **Model inputs = only the 561 feature columns** (`f001_...` to `f561_...`, i.e. `df.iloc[:, 11:]`).
  The first 11 columns are metadata. `cov_own`, `cov_same_other`, `cov_different`, `cov_unlabelled` (how much of
  the window is the row's own activity / other / unlabelled) are **computed from the labels and leak the answer**;
  `row_id`, `exp`, `centre`, `padded` aren't features either. Use them only for analysis.
- Values are in raw units (the official file is min-max scaled to [-1, 1] with unpublished constants).
- **One window length per model.** Train and test on the same window length; never mix lengths in one model or
  move a model across lengths. Band energies, max/mean frequency are defined in Hz and comparable across lengths,
  but statistics over the spectrum (mean, energy, entropy, ...) change scale with window length.
- **Caveats for the write-up:**
  - The gravity (0.3 Hz) and gyro (0.1 Hz) filters run over the whole recording, so every window carries a few
    seconds of past context, equally at every length. Say "window length", not "seconds of information".
  - The open conventions were matched to the official 2.56 s features, which may slightly favour 2.56 s.
  - Some long windows start within the filters' first seconds (start-up transient); a handful of rows.
  - Report the spread over folds before calling one window length best (e.g. 5.12 vs 7.68 s).
  - 561 features vs 7,767 rows: keep any tuning or feature selection inside the training folds.

```python
import pandas as pd
df = pd.read_csv('traditional_ml_561/features561_7.68s_train.csv')
X, y, fold = df.iloc[:, 11:], df['activity'], df['fold']   # 561 features only
for k in range(5):
    fit, val = fold != k, fold == k
    # model.fit(X[fit], y[fit]); model.predict(X[val])
```

## ConvGRU: raw windows (`convgru/`)

- **Input:** the raw signal, 9 channels (body acc xyz, gravity xyz, gyro xyz) x W samples, filtered as in
  `Modelling_ConvGRU.ipynb` (zero-phase). The ConvGRU learns its own features, so it doesn't use the 561.
- **Files:** `*_train_dense.npz` = training windows, one every 0.5 s, labelled by the centre sample (23,116 at
  7.68 s). `*_train_anchors.npz` / `*_test_anchors.npz` = the official rows (scoring, and the official-rows-only
  control run). Arrays: `X` (n, 9, W), `y`, `subject_id`, `fold`, `exp`, `centre`, `channels`.
- **Identical to the ConvGRU notebook's own windows** (its code run against these files: same windows, labels,
  values; `dataset_code/checks/check_vs_convgru_notebook.py`).
- **Limitation:** dense windows over-represent transitions vs the official rows (4-10x vs about 3x for basic
  activities): an official row needs its whole 2.56 s inside the segment, a dense window only its centre, so short
  transitions (21 of 44 SIT_TO_STAND segments) appear in training but never in scoring. Control: train on
  `*_train_anchors.npz`. Report training-set sizes next to any ConvGRU vs traditional ML comparison.
- Dense X is about 330 MB in memory as float32: load it once.

```python
import numpy as np
d = np.load('convgru/nn_7.68s_train_dense.npz')
X, y, fold = d['X'], d['y'], d['fold']
```

## ConvGRU, matched to traditional ML (`convgru_causal/`)

For a strict ConvGRU vs traditional ML comparison: the raw windows are cut from **exactly the signals the 561 features
are computed from** (causal filtering + 0.1 Hz gyro high-pass, `hapt561.signals`), at exactly the same windows.
Then the only differences between the two families are the model and its input (learned vs hand-crafted features).

- **Same keys and rows as `convgru/`**: `X`, `y`, `subject_id`, `fold`, `exp`, `centre`, `channels`. Swap the folder name.
- **`X` is (n, 20, W)**: all 20 signals behind the 561, in this order (see `channels`):
  0-8 body acc xyz, gravity xyz, gyro xyz (the same 9 signals as `convgru/`, so `X[:, :9]` is a drop-in);
  9-14 body-acc jerk xyz, gyro jerk xyz; 15-19 magnitudes (body acc, gravity, gyro, body-acc jerk, gyro jerk).
  **The model owner picks the channels**; report which.
- Checked (`dataset_code/export_convgru_causal.py`): labels/subjects = official, folds right, same rows and centres as
  `convgru/` (7.68 s dense: 3 of 23,116 windows dropped, they would need padding after the shift), and the 561
  features recomputed from the anchor windows reproduce `traditional_ml_561/` exactly.
- Differences from `convgru/`: causal (not zero-phase) filtering, so signals lag the labels slightly (as in the
  official features); gyro high-pass; windows 1 sample earlier. Augmentation is the model owner's choice: report it.

## Code (`dataset_code/`)

- `561/`: the 561 extractor (`hapt561.py`), generator (`export_561.py`), validation against the official values
  (`validate_561.py`, `agreement_2.56s.csv`), model check, 14 unit tests, `REPORT.md`.
- `raw_windows.py`, `window_features.py`: window anchors, folds, `scores()`, and `get_nn_windows()` for the ConvGRU files.
- `checks/`: tests for the ConvGRU windows, incl. the comparison against the ConvGRU notebook.
- The raw HAPT data goes in `data/raw/hapt/` (in the repo); the exports write into this folder. All
  paths are set in `dataset_code/paths.py`, so the scripts run from any folder.

### Rebuilding the datasets

Run each script with `python data/rebuilt_windows/<script>` from the repo root (any folder works; needs
`data/raw/hapt/`, which is in the repo). Paths below are relative to this folder:

| Script | Output |
|---|---|
| `dataset_code/561/export_561.py` | `traditional_ml_561/`: the 561 features recomputed at each window length (LogReg, SVM, RF) |
| `dataset_code/checks/export_convgru.py` | `convgru/`: raw windows filtered as in `Modelling_ConvGRU.ipynb` |
| `dataset_code/export_convgru_causal.py` | `convgru_causal/`: raw windows on the same signals and rows as the 561 features |
| `dataset_code/561/test_561.py` | Unit and consistency tests for the feature code (14 checks) |
| `dataset_code/561/validate_561.py` | Compares our 2.56 s features with the official `X_train.txt`, per feature (`561/REPORT.md`) |
| `dataset_code/561/model_check_561.py` | Same model on official vs rebuilt 2.56 s features (macro-F1, default settings) |

Run the exports in this order (the ConvGRU-causal export checks itself against the other two):
`export_561.py` (about 1 min), then `export_convgru.py`, then `export_convgru_causal.py`.
Rerunning them reproduces the shared datasets: rows, labels, subjects and folds exactly, and every feature value
exactly in the environment that built them (checked 2026-11-29). With a different numpy/scipy build the feature values
can differ in the last digits (checked: at most 0.03% of a feature's spread, in one entropy feature; raw windows within
1e-6), which does not change any result.
