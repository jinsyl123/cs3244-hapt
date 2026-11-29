# Temporal context

Does giving the model more than one 2.56 s window help with the short transitions?

| Folder | Question |
|---|---|
| [`neighbour_features/`](neighbour_features) | Add the features of the adjacent windows to each row |
| [`longer_windows/`](longer_windows) | Rebuild the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s: datasets, code, and evidence that the rebuild can be trusted |

The models trained on the longer-window datasets are in [`../06_window_tuning/`](../06_window_tuning) (SVM) and
[`../07_convgru/`](../07_convgru) (ConvGRU).
