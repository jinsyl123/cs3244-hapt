# Data

All data used by the project. The raw data is the HAPT dataset from the UCI Machine Learning Repository:
<https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions>

| Folder | What | In git? |
|---|---|---|
| [`raw/`](raw) | The original HAPT dataset (UCI dataset 341), unchanged: raw recordings, official 561 features, labels | yes |
| [`initial_processing/`](initial_processing) | `hapt_train.csv` (7,767 x 564) and `hapt_test.csv` (3,162 x 564): the official features as one CSV per split, made by [`01_preprocessing_and_eda/convert_data.ipynb`](../01_preprocessing_and_eda/convert_data.ipynb) | yes |
| [`pruned/`](pruned) | `keep_cols.csv` (356 of 561 features), `excluded_cols_with_reasons.csv`, `hapt_train_pruned.csv`, made by [`01_preprocessing_and_eda/Manual Prune Final.ipynb`](../01_preprocessing_and_eda/Manual%20Prune%20Final.ipynb) | yes |
| [`rebuilt_windows/`](rebuilt_windows) | The 561 features and raw-signal windows rebuilt at 1.28 / 2.56 / 5.12 / 7.68 s | `traditional_ml_561/` (the CSVs for 06) and `dataset_code/`: yes. `convgru/`, `convgru_causal/` (630 MB): no, Drive link or rebuild with `rebuilt_windows/dataset_code/` |

To rebuild `initial_processing/`, run `01_preprocessing_and_eda/convert_data.ipynb` (a few seconds).

## Initial-processing CSV format

- Columns: `subject_id`, `activity_id` (1-12), `activity` (class name), then the 561 features in `features.txt` order.
- Rows are exactly the rows of `X_*.txt`, `y_*.txt` and `subject_id_*.txt`, in the same order: by subject, and in time
  order within each subject. Don't shuffle before computing anything that uses neighbouring rows.
- `features.txt` repeats 14 names three times each (the axis index was never incremented). Those columns have their
  0-based feature position appended, e.g. `tBodyAcc-ropy-1_22`, `_23`, `_24` (X, Y, Z).
- No preprocessing beyond joining the files: no scaling, dropping or deduplicating columns. The features are already
  min-max scaled to [-1, 1] by UCI.

Citation: Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition
Using Smartphones. *Neurocomputing* 171 (2016) 754-767.
