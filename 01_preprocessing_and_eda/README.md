# Preprocessing & EDA

Data splits, class imbalance, boxplots, PCA, manual feature pruning.

Owner: 

## Before you commit
- [ ] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [ ] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [ ] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is scored once
- [ ] Reports macro recall (primary), transition recall and per-class recall
- [ ] Hyperparameters were tuned, and the search grid is shown

## Contents

| File | What | Run |
|---|---|---|
| `convert_data.ipynb` | UCI txt files -> `data/initial_processing/hapt_train.csv`, `hapt_test.csv` | first, a few seconds |

## Data

Reads `data/raw/hapt/` (in the repo; `bash ../data/get_hapt.sh` re-downloads it) and writes `data/initial_processing/`.
