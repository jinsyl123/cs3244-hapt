# data/

```
data/
├── get_hapt.sh     downloads the UCI HAPT zip and unzips it into raw/hapt/
├── build_csv.py    raw/hapt/ -> processed/hapt_train.csv, processed/hapt_test.csv
├── raw/
│   └── hapt/       the UCI download, unchanged (README.txt, features.txt, activity_labels.txt, Train/, Test/, RawData/)
└── processed/
    ├── hapt_train.csv   7,767 x 564 (21 train subjects)
    └── hapt_test.csv    3,162 x 564 (9 test subjects)
```

Both folders are committed, so a fresh clone has everything. To rebuild from scratch:

```bash
bash data/get_hapt.sh        # only if data/raw/hapt/ is missing
python data/build_csv.py
```

## Processed CSV format

- Columns: `subject_id`, `activity_id` (1-12), `activity` (class name), then the 561 features in `features.txt` order.
- Rows are exactly the rows of `X_*.txt`, `y_*.txt` and `subject_id_*.txt`, in the same order: by subject, and in time
  order within each subject. Don't shuffle before computing anything that uses neighbouring rows.
- `features.txt` repeats 14 names three times each (the axis index was never incremented). Those columns have their
  0-based feature position appended, e.g. `tBodyAcc-ropy-1_22`, `_23`, `_24` (X, Y, Z).
- No preprocessing beyond joining the files: no scaling, dropping or deduplicating columns. The features are already
  min-max scaled to [-1, 1] by UCI.

Source: Reyes-Ortiz et al., UCI Machine Learning Repository, dataset 341.
