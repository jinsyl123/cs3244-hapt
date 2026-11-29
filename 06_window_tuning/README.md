# Temporal context: window length (SVM)

SVM results on the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s. Loads `../data/rebuilt_windows/traditional_ml_561/`.

Owner: 

## Before you commit
- [x] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [x] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [x] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is not used
- [x] Reports macro recall (primary), transition recall and per-class recall
- [x] Viterbi settings tuned at each window with nested CV (grid in the setup cell); SVM C and γ fixed from `../02_baselines/SVM.ipynb`
- [x] Compares every window length against the rebuilt 2.56 s, not the official file (see `../05_temporal_windows/README.md`)

## Contents

| File | What | Run |
|---|---|---|
| `Window_Tuning_SVM.ipynb` | SVM trained and tuned (nested CV) at each window length, 1.28 / 2.56 / 5.12 / 7.68 s; which length is best | |

## Data

- `../data/rebuilt_windows/traditional_ml_561/` (in git): the 561 features at each window length
- `../data/initial_processing/hapt_train.csv` (column names only) and `../data/raw/hapt/RawData/labels.txt`
- `../data/rebuilt_windows/convgru_causal/nn_7.68s_train_anchors.npz` (in git): raw signals for the §4 plots only
- `Results/window_tuning/nested.pkl` (in git, 3.5 MB): the nested-CV results behind the saved outputs. The notebook loads it,
  so a run from a fresh clone takes about 30 s and reproduces every saved output. Set `RECOMPUTE = True` in the setup cell
  to redo the nested CV instead.

Validation only: the test set is not used (only the final model, ConvGRU, is scored on it).

Run on Python 3.13.13, numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0.
