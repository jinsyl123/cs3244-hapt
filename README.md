# Recognising postural transitions in smartphone activity data (CS3244, PG-##)

We classify 12 activities from the HAPT smartphone dataset: 6 basic activities and 6 short postural transitions such
as Sit-to-Lie. Transitions are rare and short, so the work focuses on getting them right: baselines first, then
sequence smoothing (Viterbi), a two-layer gate + specialist model, more temporal context (neighbouring windows and
longer windows), and a ConvGRU on the raw signals.

> Presentation video: `PG-##.mp4` · Built datasets (Drive): [link] · Slides: [link]

## Repository map

Folders follow the order of the presentation. Each folder is self-contained and has its own `README.md`.

| Folder | Presentation section | What it shows |
|---|---|---|
| [`01_preprocessing_and_eda/`](01_preprocessing_and_eda) | Preprocessing & EDA | Data splits, class imbalance, boxplots, PCA, manual feature pruning |
| [`02_baselines/`](02_baselines) | Baseline models & results | Logistic regression, SVM, random forest: tuning, macro and per-class metrics, error analysis |
| [`03_viterbi/`](03_viterbi) | Viterbi smoothing | HMM smoothing over the best baseline's predictions, before/after per subject fold |
| [`04_two_layer/`](04_two_layer) | Two-layer architecture | Gate (basic vs transition) + specialist, compared with the best baseline |
| [`05_temporal_context/`](05_temporal_context) | Temporal context | `neighbour_features/`: features from adjacent windows. `longer_windows/`: the 561 features rebuilt at 1.28 / 2.56 / 5.12 / 7.68 s (the datasets that 06 and 07 train on) |
| [`06_window_tuning/`](06_window_tuning) | Traditional ML, different window lengths | SVM trained and tuned at each window length; which length is best |
| [`07_convgru/`](07_convgru) | Deep learning | ConvGRU on raw signal windows at the best window length, tuning and explainability |
| [`data/`](data) | n/a | `raw/hapt/`: the UCI HAPT download. `initial_processing/`: `hapt_train.csv`, `hapt_test.csv` (see [`data/README.md`](data/README.md)) |
| [`scripts/`](scripts) | n/a | `make_submission_zip.sh` builds `PG-##.zip` from this repo |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# data/raw/ and data/initial_processing/ are already in the repo; data/README.md says how to rebuild them
bash data/get_hapt.sh 05_temporal_context/longer_windows   # or into a folder that expects it next to its code
```

Each folder's README says where it expects the data. The window-length datasets (about 950 MB) are not in git:
download them from the Drive link above into `05_temporal_context/longer_windows/datasets/`, or rebuild them
exactly with the scripts in that folder (a few minutes).

## Evaluation protocol (shared by every model)

- **Split:** the official HAPT split, 21 training subjects and 9 test subjects. Rows and labels are never changed.
- **Model selection:** 5-fold cross-validation grouped by subject, on the training subjects only.
- **Primary metric:** macro recall over the 12 classes, reported with transition recall and per-class recall.
  Macro-F1 is secondary.
- **Test set:** used once per final model, after all choices are fixed.

## Results

Test-set scores of each final model, copied from each folder's notebook.

| Model | Macro recall | Transition recall | Source |
|---|---|---|---|
| Logistic regression | | | `02_baselines/` |
| SVM | | | `02_baselines/` |
| Random forest | | | `02_baselines/` |
| Best baseline + Viterbi | | | `03_viterbi/` |
| Two-layer | | | `04_two_layer/` |
| Best window length (SVM) | | | `06_window_tuning/` |
| ConvGRU | | | `07_convgru/` |

## References

- Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition Using
  Smartphones. *Neurocomputing* 171 (2016) 754-767. Data: UCI Machine Learning Repository, dataset 341.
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
