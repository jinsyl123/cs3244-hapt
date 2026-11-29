# Baseline models

Logistic regression, SVM and random forest on the official features: tuning with nested CV, macro and per-class recall, error analysis.

| Notebook | What it does | Reads |
|---|---|---|
| [`LogReg.ipynb`](LogReg.ipynb) | Logistic regression: all 561 vs pruned columns, C tuned with nested CV, final model, error analysis on the validation folds | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) |
| [`SVM.ipynb`](SVM.ipynb) | SVM: RBF vs linear, all 561 vs pruned vs PCA, C and γ tuned with nested CV, final model, error analysis on the validation folds | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) |
| [`RF.ipynb`](RF.ipynb) | Random forest on the 356 pruned columns: random search over 36 settings (nested CV, then 5-fold CV), final settings checked with 500 trees and 3 seeds, error analysis on the validation folds | [`hapt_train_pruned.csv`](../data/pruned/hapt_train_pruned.csv) |

The pruning from [`Manual_Pruning.ipynb`](../01_preprocessing_and_eda/Manual_Pruning.ipynb) is redone inside each CV fold
in `LogReg` and `SVM`. `RF` uses the fixed 356 columns chosen on all 21 training subjects, so its CV scores are slightly
optimistic (the validation subjects' labels helped pick the columns).
