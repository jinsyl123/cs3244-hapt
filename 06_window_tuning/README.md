# Temporal context: window length (SVM)

SVM results on the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s. Loads `../data/rebuilt_windows/traditional_ml_561/`.

Owner: 

## Before you commit
- [ ] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [ ] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [ ] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is scored once
- [ ] Reports macro recall (primary), transition recall and per-class recall
- [ ] Hyperparameters were tuned, and the search grid is shown
- [ ] Compares every window length against the rebuilt 2.56 s, not the official file (see `../05_temporal_windows/README.md`)

## Contents

| File | What | Run |
|---|---|---|
| `Window_Tuning_SVM.ipynb` | SVM trained and tuned (nested CV) at each window length, 1.28 / 2.56 / 5.12 / 7.68 s; which length is best | |

## Data

- `../data/rebuilt_windows/traditional_ml_561/` (in git): the 561 features at each window length
- `../data/initial_processing/hapt_train.csv` (column names only) and `../data/raw/hapt/RawData/labels.txt`
- `../data/rebuilt_windows/convgru_causal/nn_7.68s_train_anchors.npz` (raw signals for the §4 plots only): **not in git**,
  get it from the Drive link or rebuild it with `../data/rebuilt_windows/dataset_code/`
