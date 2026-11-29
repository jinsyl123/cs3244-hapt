# Temporal context

Does giving the model more than one 2.56 s window help with the short transitions?

| Folder | Question |
|---|---|
| [`neighbour_features/`](neighbour_features) | Add the features of the adjacent windows to each row |
| [`longer_windows/`](longer_windows) | Rebuild the 561 features at 1.28 / 2.56 / 5.12 / 7.68 s: datasets, code, and evidence that the rebuild can be trusted |
| [`window_tuning/`](window_tuning) | Which window length gives the best SVM? Uses the datasets from `longer_windows/` |

The ConvGRU on the same window lengths is in [`../06_convgru/`](../06_convgru).
