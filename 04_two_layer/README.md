# Two-layer architecture

Gate (basic vs transition) + specialist model, compared with the best baseline.

Owner: 

## Before you commit
- [ ] Notebook runs top to bottom from this folder (Restart & Run All) with outputs saved
- [ ] Data paths are relative (no `/Users/...` or `C:\...`); say below where the data must be
- [ ] Model choices use 5-fold CV grouped by subject on the training subjects; the test set is scored once
- [ ] Reports macro recall (primary), transition recall and per-class recall
- [ ] Hyperparameters were tuned, and the search grid is shown
- [ ] Uses the best baseline from `02_baselines/` as gate/specialist
- [ ] Error analysis of specific instances

## Contents

| File | What | Run |
|---|---|---|
| `twolayerfinal.ipynb` | Flat 12-class LR vs two-layer LR (gate: 6 basic + "transition", then a transition specialist), 5-fold CV by subject, C tuned inside each fold | under a minute |

## Data

`../data/pruned/hapt_train_pruned.csv` (the 356 columns kept by `01_preprocessing_and_eda/Manual Prune Final.ipynb`).

**Pruning.** This notebook uses the fixed 356-column list, chosen once on all 21 training subjects. The other model
notebooks redo the pruning inside each CV fold. We checked the effect: redoing it per fold lowers macro recall from
0.8305 to 0.8243 for two-layer LR and from 0.8463 to 0.8431 for flat LR (transition recall 0.7209 to 0.7087 and
0.7522 to 0.7480). Flat LR still beats two-layer LR, so the conclusion is the same.
