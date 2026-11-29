# Window length (SVM)

Which window length (1.28 / 2.56 / 5.12 / 7.68 s) is best for the traditional ML model. Validation only: no test set.

| Notebook | What it does | Reads | Writes |
|---|---|---|---|
| [`Window_Tuning_SVM.ipynb`](Window_Tuning_SVM.ipynb) | SVM + Viterbi at each window length, Viterbi settings tuned with nested CV, per-class recall | [`traditional_ml_561/`](../data/rebuilt_windows/traditional_ml_561) (features at each length), [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) (column names), [`labels.txt`](../data/raw/hapt/RawData/labels.txt), [`nn_7.68s_train_anchors.npz`](../data/rebuilt_windows/convgru_causal/nn_7.68s_train_anchors.npz) (signal plots) | [`nested.pkl`](Results/window_tuning/nested.pkl) |

`nested.pkl` caches the nested-CV results behind the saved outputs, so a run takes about 30 s. Set `RECOMPUTE = True`
in the setup cell to redo the nested CV.
