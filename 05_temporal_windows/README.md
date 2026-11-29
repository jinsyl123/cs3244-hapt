# Temporal context: does a longer window help?

Evidence and slide figures for the window-length experiments (1.28 / 2.56 / 5.12 / 7.68 s). The rebuilt datasets
and the code that builds them are in [`../data/rebuilt_windows/`](../data/rebuilt_windows). The results of the
experiments themselves are in the window-tuning notebook ([`../06_window_tuning/`](../06_window_tuning), SVM) and the
ConvGRU notebooks ([`../07_convgru/`](../07_convgru)).

## Setup

1. Raw HAPT dataset (UCI dataset 341): in `data/raw/hapt/`, already in the repo ([source](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)).
   Rebuilt datasets: in `data/rebuilt_windows/`, also in the repo (or rebuild them, see the README there).
2. `pip install -r requirements.txt` (repo root): numpy, pandas, scipy, scikit-learn, matplotlib.
3. Run every command from this folder.

Run on Python 3.13.3, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1. The saved outputs are the reference results; a
rerun on other library versions can differ in the third decimal (e.g. rebuilt macro recall 0.840 vs 0.839).

## Contents

| Path | What | Run |
|---|---|---|
| `Why_Longer_Windows.ipynb` | Evidence for the three temporal-window slides, training set only: (1) transition durations vs the 2.56 s window, (2) the baselines' cross-validation errors, mostly mirror pairs such as Stand-to-Lie vs Sit-to-Lie, (3) what each window length sees, (4) how closely our rebuilt 561 features match the official ones | Run all, about 2 min |
| `slide_figures.py` | The code behind the notebook: every number and figure on those slides. Writes `figures/` | `python slide_figures.py` |
| `gain_figure.py` | Key Findings figure: gain in validation macro recall from a longer window, each model against its own 2.56 s window (SVM to 5.12 s, ConvGRU to 7.68 s). Plots fixed numbers from `Window_Tuning_SVM.ipynb` and the ConvGRU notebook; runs no models | `python gain_figure.py` |
| `figures/` | The slide figures (`fig15_durations`, `fig16_timeline`, `fig17_model_score`, `fig17_agreement`, `fig_gain`) | written by `slide_figures.py` |
| `../data/rebuilt_windows/traditional_ml_561/` | **Data:** the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s, train and test. `feature_spec_561.csv` lists every feature and how closely it matches the official one; `manifest.json` gives the settings and row counts | load directly, see below |
| `../data/rebuilt_windows/convgru/`, `convgru_causal/` | **Data:** raw-signal windows for the ConvGRU at the same 4 lengths. `convgru/` is filtered as in `Modelling_ConvGRU.ipynb` (9 signals); `convgru_causal/` is filtered like the 561 features (20 signals; the first 9 match `convgru/`) | `np.load`, see `../data/rebuilt_windows/README.md` |
| `../data/rebuilt_windows/dataset_code/` | Builds the window-length datasets from the raw recordings: how to rebuild them is in `../data/rebuilt_windows/README.md` | see there |

### Loading the data

```python
import pandas as pd
df = pd.read_csv('../data/rebuilt_windows/traditional_ml_561/features561_7.68s_train.csv')
X, y, fold = df.iloc[:, 11:], df['activity'], df['fold']   # model inputs = the 561 feature columns only
```

The first 11 columns are metadata. The `cov_*` columns are computed from the labels, so never use them as inputs.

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
