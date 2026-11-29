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
| `LogReg.ipynb` (was `LogReg_final`) | Logistic regression: baseline, all 561 vs pruned columns, C tuned with nested CV, final model, test set, error analysis | |
| `SVM.ipynb` (was `SVM_final`) | SVM: RBF vs linear, all 561 vs pruned vs PCA, C and gamma tuned with nested CV, final model, test set, error analysis | |

## Data

`../data/initial_processing/hapt_train.csv` and `hapt_test.csv`. The manual pruning (`01_preprocessing_and_eda/Manual_Pruning.ipynb`)
runs inside each CV fold as the first step of each model, so every fold chooses its columns from its own training
subjects. On all 21 training subjects it keeps the same 356 columns as `../data/pruned/keep_cols.csv`.
