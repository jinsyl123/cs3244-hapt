# Baseline models

Logistic regression and SVM on the official features: tuning with nested CV, macro and per-class recall, error analysis.

| Notebook | What it does | Reads |
|---|---|---|
| [`LogReg.ipynb`](LogReg.ipynb) | Logistic regression: all 561 vs pruned columns, C tuned with nested CV, final model, error analysis on the validation folds | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) |
| [`SVM.ipynb`](SVM.ipynb) | SVM: RBF vs linear, all 561 vs pruned vs PCA, C and γ tuned with nested CV, final model, error analysis on the validation folds | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) |

The pruning from [`Manual_Pruning.ipynb`](../01_preprocessing_and_eda/Manual_Pruning.ipynb) is redone inside each CV fold.
