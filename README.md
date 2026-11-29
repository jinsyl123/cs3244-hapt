# Recognising postural transitions in smartphone activity data (CS3244, PG-##)

We classify 12 activities from the HAPT smartphone dataset: 6 basic activities and 6 short postural transitions such
as Sit-to-Lie. Transitions are rare and short, so the work focuses on getting them right: baselines first, then
sequence smoothing (Viterbi), a two-layer gate + specialist model, longer windows, and a ConvGRU on the raw signals.

> Presentation video: `PG-##.mp4` · ConvGRU run cache (Drive): [link] · Slides: [Canva](https://canva.link/p4v5w284j514vgv)

## Repository map

Folders follow the order of the presentation. Each folder is self-contained and has its own `README.md`.

| Folder | Presentation section | What it shows |
|---|---|---|
| [`01_preprocessing_and_eda/`](01_preprocessing_and_eda) | Preprocessing & EDA | Data splits, class imbalance, boxplots, PCA, manual feature pruning |
| [`02_baselines/`](02_baselines) | Baseline models & results | Logistic regression, SVM, random forest: tuning, macro and per-class metrics, error analysis |
| [`03_viterbi/`](03_viterbi) | Viterbi smoothing | HMM smoothing over the best baseline's predictions, before/after per subject fold |
| [`04_two_layer/`](04_two_layer) | Two-layer architecture | Gate (basic vs transition) + specialist, compared with the best baseline |
| [`05_temporal_windows/`](05_temporal_windows) | Longer windows | Why look beyond 2.56 s, and the code that rebuilds the 561 features and raw windows at 1.28 / 2.56 / 5.12 / 7.68 s (written to `data/rebuilt_windows/`, which 06 and 07 train on) |
| [`06_window_tuning/`](06_window_tuning) | Traditional ML, different window lengths | SVM trained and tuned at each window length; which length is best |
| [`07_convgru/`](07_convgru) | Deep learning | ConvGRU (CNN → bidirectional GRU) on raw 7.68 s signal windows: tuning, controls at 2.56 / 5.12 s and on traditional ML's rows and signals, error analysis and explainability, trained weights |
| [`08_summary/`](08_summary) | Key Findings & Conclusion | The gain chart (each model vs its own 2.56 s window) and every number on the last two slides, with the file in 05, 06 or 07 it comes from |
| [`data/`](data) | n/a | All data, in one place: `raw/` (HAPT), `initial_processing/` (`hapt_train.csv`, `hapt_test.csv`), `pruned/` (356 kept features), `rebuilt_windows/` (window-length datasets). `raw/`, `initial_processing/` and `pruned/` are in git |
| [`scripts/`](scripts) | n/a | `make_submission_zip.sh` builds `PG-##.zip` from this repo |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# data/raw/ and data/initial_processing/ are already in the repo (see data/README.md)
```

All data lives under [`data/`](data) (see its README) and is in git, including the window-length datasets in
`data/rebuilt_windows/` (561-feature CSVs and ConvGRU windows). They can also be rebuilt with the scripts in
`data/rebuilt_windows/dataset_code/` (a few minutes).

The ConvGRU's trained weights are in git (`07_convgru/results/models/`). Its run cache (`07_convgru/results/runs/`,
178 MB) is not: copy it from Drive to re-run the ConvGRU notebook in about a minute instead of retraining (about 2 h
on a GPU).

## Evaluation protocol (shared by every model)

- **Split:** the official HAPT split, 21 training subjects and 9 test subjects. Rows and labels are never changed.
- **Model selection:** 5-fold cross-validation grouped by subject, on the training subjects only.
- **Primary metric:** macro recall over the 12 classes, reported with transition recall and per-class recall.
  Macro-F1 is secondary.
- **Test set:** used once per final model, after all choices are fixed.
- **Feature pruning (561 → 356 columns, `01_preprocessing_and_eda/`):** redone inside each CV fold, on that fold's
  training subjects only. Two exceptions: `04_two_layer` and `02_baselines/RF.ipynb` use the fixed 356-column list chosen on all 21
  training subjects. Redoing it per fold lowers macro recall slightly (two-layer 0.8305 → 0.8243, flat LR
  0.8463 → 0.8431), and flat LR still beats two-layer.

## Results

Test-set scores of each final model, copied from each folder's notebook.

| Model | Macro recall | Transition recall | Source |
|---|---|---|---|
| Logistic regression | | | `02_baselines/` |
| SVM | | | `02_baselines/` |
| Random forest | | | `02_baselines/` |
| Best baseline + Viterbi | | | `03_viterbi/` |
| Two-layer | | | `04_two_layer/` |
| ConvGRU, 7.68 s (seed 0 · 3-seed ensemble) | 0.938 · 0.967 | 0.915 · 0.954 | `07_convgru/` |
| ConvGRU, 7.68 s, traditional ML's rows and signals (seed 0 · ensemble) | 0.962 · 0.970 | 0.945 · 0.962 | `07_convgru/` |

Window length (`06_window_tuning/`) is chosen on validation only and has no test score: for SVM + Viterbi (L = 2),
5.12 s is best, with nested-CV macro recall 0.9339 (0.9129 at 2.56 s).

## References

- Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition Using
  Smartphones. *Neurocomputing* 171 (2016) 754-767. Data: UCI Machine Learning Repository, [dataset 341](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions).
- (add the other works cited in the presentation)

## Team

| Member | Main contribution | Folder |
|---|---|---|
| | | |

## Submission (Canvas, due W15 Sunday 23:59)

```
PG-##.mp4                              ← presentation video, 15 min max
PG-##.zip
├── README.pdf                         ← this README exported: narrates the zip, links to cited works
├── Statement_of_Independent_Work.pdf  ← see outline below
└── source_code/                       ← this repo (01_preprocessing_and_eda … 07_convgru)
```

TEAMMATES peer ratings are submitted separately on TEAMMATES, not in the zip.

### Statement of Independent Work (outline, TODO)

Check the wording against the Appendix of the project brief.

- **Members:** name and student ID of each member
- **Declaration:** the work is our group's own; outside ideas, code and data are acknowledged
- **External code and tools:** libraries, adapted code, generative AI tools and what they were used for
- **References:** the dataset paper above plus every work cited in the video
