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
| `Convert_Data.ipynb` (was `convert_data`) | UCI txt files -> `data/initial_processing/hapt_train.csv`, `hapt_test.csv` | first, a few seconds |
| `EDA.ipynb` (was `EDA_compilation`) | Dataset overview, class balance, feature-group EDA, PCA, overall findings | after Convert_Data, about 10 s |
| `Manual_Pruning.ipynb` (was `Manual Prune Final`) | 5 pruning steps (561 -> 356 columns), CV check that pruning loses no accuracy; writes `data/pruned/` | after Convert_Data, about 1.5 min |

## Data

Uses `../data/raw/hapt/` (the UCI files) and writes `../data/initial_processing/` (`hapt_train.csv`, `hapt_test.csv`) and `../data/pruned/`.
