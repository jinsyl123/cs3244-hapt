# Two-layer architecture

A gate (6 basic activities + "transition") followed by a transition specialist, compared with a flat 12-class model.

| Notebook | What it does | Reads | Writes |
|---|---|---|---|
| [`Two_Layer.ipynb`](Two_Layer.ipynb) | Flat 12-class LR vs two-layer LR, 5-fold CV by subject, C tuned inside each fold, error analysis | [`hapt_train_pruned.csv`](../data/pruned/hapt_train_pruned.csv) | `two_layer_*.csv` in this folder (metrics, chosen C, per-instance predictions, error examples) |
