# Baseline models

Logistic regression, SVM and random forest on the 561 features: tuning, macro and per-class metrics, explainability.

Owner: 

## Before you commit
- [ ] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [ ] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [ ] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is scored once
- [ ] Reports macro recall (primary), transition recall and per-class recall
- [ ] Hyperparameters were tuned, and the search grid is shown
- [ ] Error analysis of specific misclassified instances, not only the aggregated confusion matrix

## Contents

| File | What | Run |
|---|---|---|
| `LogReg.ipynb` | Logistic regression: baseline, all 561 vs pruned columns, C tuned with nested CV, final model, error analysis on the validation folds | |
| `SVM.ipynb` | SVM: RBF vs linear, all 561 vs pruned vs PCA, C and gamma tuned with nested CV, final model, error analysis on the validation folds | |
| `RF.ipynb` | Random forest on the fixed 356 pruned columns: baseline, random search over 36 settings (nested CV, then 5-fold CV), final settings checked with 500 trees and 3 seeds, error analysis on the validation folds | about 1 hour |

## Data

`../data/initial_processing/hapt_train.csv` (the test set is not used here). The manual pruning (`01_preprocessing_and_eda/Manual_Pruning.ipynb`)
runs inside each CV fold as the first step of each model, so every fold chooses its columns from its own training
subjects. On all 21 training subjects it keeps the same 356 columns as `../data/pruned/keep_cols.csv`.
`RF.ipynb` instead reads `../data/pruned/hapt_train_pruned.csv`, the fixed 356 columns chosen on all 21 training
subjects (see Feature pruning in the main README).
