# Viterbi smoothing

HMM / Viterbi smoothing applied to the best of the three baselines; before/after scores per subject fold.

Owner: 

## Before you commit
- [ ] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [ ] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [ ] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is scored once
- [ ] Reports macro recall (primary), transition recall and per-class recall
- [ ] Hyperparameters were tuned, and the search grid is shown
- [ ] Built on the best baseline from `02_baselines/` with its tuned settings
- [ ] Error analysis of specific instances the smoothing fixed or broke

## Contents

| File | What | Run |
|---|---|---|
| `Viterbi_SVM.ipynb` (was `viterbi_svm_final`) | Viterbi / HMM smoothing over the final SVM's per-window probabilities: decoders tuned with nested CV, before/after per fold, test set | |

## Data

`../data/initial_processing/hapt_train.csv` and `hapt_test.csv` (rows in time order within each subject).
