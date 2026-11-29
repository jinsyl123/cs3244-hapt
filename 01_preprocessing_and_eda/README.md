# Preprocessing & EDA

Turns the raw UCI files into CSVs, explores the data, and prunes the 561 features to 356.

| Notebook | What it does | Reads | Writes |
|---|---|---|---|
| [`Convert_Data.ipynb`](Convert_Data.ipynb) | Joins the official UCI text files into one CSV per split. Run first | [`data/raw/hapt/`](../data/raw/hapt) | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv), [`hapt_test.csv`](../data/initial_processing/hapt_test.csv) |
| [`EDA.ipynb`](EDA.ipynb) | Dataset overview, class imbalance, boxplots by feature group, PCA | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) | |
| [`Manual_Pruning.ipynb`](Manual_Pruning.ipynb) | 5 pruning steps (561 → 356 columns) and a CV check that pruning loses no accuracy | [`hapt_train.csv`](../data/initial_processing/hapt_train.csv) | [`data/pruned/`](../data/pruned) (`keep_cols.csv`, `excluded_cols_with_reasons.csv`, `hapt_train_pruned.csv`) |
