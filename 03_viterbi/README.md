# Viterbi smoothing

HMM / Viterbi smoothing over the best baseline's (SVM) predictions, using the order of windows in time.

| Notebook | What it does | Reads |
|---|---|---|
| [`Viterbi_SVM.ipynb`](Viterbi_SVM.ipynb) | Smooths the SVM's per-window probabilities with Viterbi; decoder settings tuned with nested CV; before/after scores per fold | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) |
