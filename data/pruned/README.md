# Pruned features

Made by [`01_preprocessing_and_eda/Manual Prune Final.ipynb`](../../01_preprocessing_and_eda/Manual%20Prune%20Final.ipynb) from
`../initial_processing/hapt_train.csv`, using the training subjects only.

| File | What |
|---|---|
| `keep_cols.csv` | the 356 kept feature names (of 561). Apply the same list to the test set: `test[META + keep_cols]` |
| `excluded_cols_with_reasons.csv` | the 205 dropped features and the pruning step that dropped each |
| `hapt_train_pruned.csv` | `hapt_train.csv` with only `subject_id`, `activity_id`, `activity` and the 356 kept columns (7,767 x 359) |

**How the model notebooks use it.** Some notebooks tune on this fixed 356-column list, which was chosen on all 21
training subjects. Others rerun the same pruning steps inside each CV fold, on that fold's training subjects only.
Final models, trained on all 21 training subjects, use the same 356 columns either way, so test scores are
unaffected. With the fixed list, CV scores can be very slightly optimistic, because step 5 ranks columns using the
labels of all training subjects.
