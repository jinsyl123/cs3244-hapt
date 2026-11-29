# Data

All data used by the project. The files themselves are not stored in git (too large); each folder's README says
how to get them.

| Folder | What | How to get it |
|---|---|---|
| [`raw/`](raw) | The original HAPT dataset (UCI dataset 341): raw recordings, official 561 features, labels | `bash data/get_hapt.sh` |
| [`processed/`](processed) | The team's converted and pruned data used by the baselines | see its README |
| [`rebuilt_windows/`](rebuilt_windows) | The 561 features and raw-signal windows rebuilt at 1.28 / 2.56 / 5.12 / 7.68 s | Drive link, or rebuild with `rebuilt_windows/dataset_code/` (in git) |

Citation: Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition
Using Smartphones. *Neurocomputing* 171 (2016) 754-767.
