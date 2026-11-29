# Temporal context: does a longer window help?

Code and evidence for the window-length experiments (1.28 / 2.56 / 5.12 / 7.68 s). The data this code builds is in
[`../data/rebuilt_windows/`](../data/rebuilt_windows). The results of the experiments themselves are in the
window-tuning notebook ([`../06_window_tuning/`](../06_window_tuning), SVM) and the ConvGRU notebooks
([`../07_convgru/`](../07_convgru)), which use that data and the code in `dataset_code/`.

## Setup

1. Raw HAPT dataset (UCI dataset 341): from the repo root run `bash data/get_hapt.sh` (puts it in `data/raw/hapt/`).
   Rebuilt datasets: download them into `data/rebuilt_windows/` (see the README there), or rebuild them below.
2. `pip install -r requirements.txt` (repo root): numpy, pandas, scipy, scikit-learn, matplotlib.
3. Run every command from this folder. All data paths are set in `dataset_code/paths.py`.

## Contents

| Path | What | Run |
|---|---|---|
| `Why_Longer_Windows.ipynb` | Evidence for the three temporal-window slides, training set only: (1) transition durations vs the 2.56 s window, (2) the baselines' cross-validation errors, mostly mirror pairs such as Stand-to-Lie vs Sit-to-Lie, (3) what each window length sees, (4) how closely our rebuilt 561 features match the official ones | Run all, about 2 min |
| `slide_figures.py` | The code behind the notebook: every number and figure on those slides. Writes `figures/` | `python slide_figures.py` |
| `gain_figure.py` | Key Findings figure: gain in validation macro recall from a longer window, each model against its own 2.56 s window (SVM to 5.12 s, ConvGRU to 7.68 s). Plots fixed numbers from `Window_Tuning_SVM.ipynb` and the ConvGRU notebook; runs no models | `python gain_figure.py` |
| `figures/` | The slide figures (`fig15_durations`, `fig16_timeline`, `fig17_model_score`, `fig17_agreement`, `fig_gain`) | written by `slide_figures.py` |
| `../data/rebuilt_windows/traditional_ml_561/` | **Data:** the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s, train and test. `feature_spec_561.csv` lists every feature and how closely it matches the official one; `manifest.json` gives the settings and row counts | load directly, see below |
| `../data/rebuilt_windows/convgru/`, `convgru_causal/` | **Data:** raw-signal windows for the ConvGRU at the same 4 lengths. `convgru/` is filtered as in `Modelling_ConvGRU.ipynb` (9 signals); `convgru_causal/` is filtered like the 561 features (20 signals; the first 9 match `convgru/`) | `np.load`, see `../data/rebuilt_windows/README.md` |
| `dataset_code/` | Builds the window-length datasets from the raw recordings. How to use the datasets: `../data/rebuilt_windows/README.md` | see below |

### Loading the data

```python
import pandas as pd
df = pd.read_csv('../data/rebuilt_windows/traditional_ml_561/features561_7.68s_train.csv')
X, y, fold = df.iloc[:, 11:], df['activity'], df['fold']   # model inputs = the 561 feature columns only
```

The first 11 columns are metadata. The `cov_*` columns are computed from the labels, so never use them as inputs.

### Rebuilding the datasets (`dataset_code/`)

| Script | Output |
|---|---|
| `561/export_561.py` | `data/rebuilt_windows/traditional_ml_561/`: the 561 features recomputed at each window length (LogReg, SVM, RF) |
| `checks/export_convgru.py` | `data/rebuilt_windows/convgru/`: raw windows filtered as in `Modelling_ConvGRU.ipynb` |
| `export_convgru_causal.py` | `data/rebuilt_windows/convgru_causal/`: raw windows on the same signals and rows as the 561 features |
| `561/test_561.py` | Unit and consistency tests for the feature code (14 checks) |
| `561/validate_561.py` | Compares our 2.56 s features with the official `X_train.txt`, per feature (`561/REPORT.md`) |
| `561/model_check_561.py` | Same model on official vs rebuilt 2.56 s features (macro-F1, default settings) |

Run the exports in this order (the ConvGRU-causal export checks itself against the other two):
`561/export_561.py` (about 1 min), then `checks/export_convgru.py`, then `export_convgru_causal.py`.
Rerunning them reproduces the shared datasets exactly (checked 2026-11-29: every value in all 8 CSVs and all 24
`.npz` files identical).

## How far to trust the rebuilt features

The official dataset only ships the 561 features for 2.56 s windows, so we rebuilt them from the raw recordings.
At 2.56 s, 463 of 561 features match the official values closely (R² ≥ 0.9) and 16 are not reproduced. With the
team's final LogReg settings (C=0.1, balanced, 5 subject folds), the rebuild scores slightly lower: macro recall 0.840
vs 0.851 for the official features, transition recall 0.740 vs 0.771. Every window length is built by the same code,
so window lengths are compared only against our own rebuilt 2.56 s, never against the official file.

## Rules followed

- Rows, labels and subject folds are the official HAPT ones; only the window length changes.
- Model choices use 5-fold cross-validation grouped by subject on the 21 training subjects. The 9 test subjects are
  used once, for the final scores. The notebook and `slide_figures.py` never load the test set.

## Limitations

- 16 rebuilt features are not reproduced and 82 only roughly (`feature_spec_561.csv`); they are kept at every length.
- The open conventions were matched to the official 2.56 s features, so if anything the rebuild favours 2.56 s,
  which makes the longer-window gains conservative.
- The gravity and gyro filters run over the whole recording, so every window carries some past context at every
  length: the experiment varies the window length, not the total information available.

## Data citation

Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition Using
Smartphones. Neurocomputing 171 (2016) 754-767. UCI Machine Learning Repository, dataset 341.
