# Recognising postural transitions in smartphone activity data (CS3244, PG-02)

We classify 12 activities from the HAPT smartphone dataset: 6 basic activities and 6 short postural transitions such
as Sit-to-Lie. Transitions are rare and short, so the work focuses on getting them right.

> Presentation video: `PG-02.mp4` · ConvGRU run cache (Drive): [link] · Slides: [Canva](https://canva.link/p4v5w284j514vgv)

## Repository map

Folders follow the order of the presentation. Each has its own `README.md`.

| Folder | What it does |
|---|---|
| [`01_preprocessing_and_eda/`](01_preprocessing_and_eda) | Converts the raw data to CSVs, EDA, prunes the 561 features to 356 |
| [`02_baselines/`](02_baselines) | Logistic regression, SVM, random forest |
| [`03_viterbi/`](03_viterbi) | Viterbi smoothing over the best baseline (SVM) |
| [`04_two_layer/`](04_two_layer) | Gate (basic vs transition) + transition specialist, vs a flat model |
| [`05_temporal_windows/`](05_temporal_windows) | Why look beyond the 2.56 s window; slide figures |
| [`06_window_tuning/`](06_window_tuning) | SVM at 1.28 / 2.56 / 5.12 / 7.68 s: which window length is best |
| [`07_convgru/`](07_convgru) | ConvGRU (CNN → bidirectional GRU) on raw 7.68 s signal windows, with trained weights |
| [`08_summary/`](08_summary) | Key Findings & Conclusion: the gain chart and where each number on those slides comes from |
| [`data/`](data) | All data: raw HAPT, converted CSVs, pruned features, rebuilt window-length datasets (all in git) |
| [`scripts/`](scripts) | `make_submission_zip.sh` builds `PG-02.zip` |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run each notebook from its own folder. All data is already in [`data/`](data). The ConvGRU's run cache
(`07_convgru/results/runs/`, 178 MB) is on Drive only: with it, the ConvGRU notebook runs in about a minute instead
of retraining (about 2 h on a GPU).

## References

- Reyes-Ortiz, J.-L., Oneto, L., Samà, A., Parra, X., Anguita, D. Transition-Aware Human Activity Recognition Using
  Smartphones. *Neurocomputing* 171 (2016) 754-767. Data: UCI Machine Learning Repository, [dataset 341](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions).
- Ghate & Hemalatha (2023). A comprehensive comparison of machine learning approaches with hyper-parameter
  tuning for smartphone sensor-based human activity recognition. *Measurement: Sensors* 30, 100925.
  [doi:10.1016/j.measen.2023.100925](https://doi.org/10.1016/j.measen.2023.100925)
- Trinh & Ha (2022). An incorporation of deep temporal convolutional networks with hidden Markov models
  post-processing for sensor-based human activity recognition. *SoICT 2022*, 96-102.
  [doi:10.1145/3568562.3568610](https://doi.org/10.1145/3568562.3568610)
- Mekruksavanich & Jitpattanakul (2021). Deep Convolutional Neural Network with RNNs for Complex Activity
  Recognition Using Wrist-Worn Wearable Sensor Data. *Electronics* 10(14), 1685.
  [doi:10.3390/electronics10141685](https://doi.org/10.3390/electronics10141685)

## Team

| Member | Main contribution | Folder |
|---|---|---|
| | | |

## Submission (Canvas, due W15 Sunday 23:59)

```
PG-02.mp4                              ← presentation video, 15 min max
PG-02.zip
├── README.pdf                         ← this README exported
├── Statement_of_Independent_Work.pdf  ← members and IDs, declaration, external code and AI tools, references
└── source_code/                       ← this repo
```

TEAMMATES peer ratings are submitted separately on TEAMMATES.
