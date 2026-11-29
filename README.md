# Recognising postural transitions in smartphone activity data (CS3244, PG-02)

We classify 12 activities from the HAPT smartphone dataset: 6 basic activities and 6 short postural transitions such
as Sit-to-Lie. Transitions are rare and short, so the work focuses on getting them right.

> Presentation video: `PG-02.mp4` · Slides: [Canva](https://canva.link/p4v5w284j514vgv)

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

## Setup

Tested with Python 3.13.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # the exact versions we tested; requirements.txt lists minimum versions only
```

Or with [uv](https://docs.astral.sh/uv/), which also downloads Python 3.13 if you don't have it:

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements-lock.txt
```

Run each notebook from its own folder. All data is already in [`data/`](data). The ConvGRU's trained weights are in
git (`07_convgru/results/models/`), so its analysis notebook runs from them in about 2 minutes on a CPU. Re-running
its training notebook retrains every model (about 2–2.5 h on a GPU), and the retrained numbers will differ slightly
from the saved ones (see [`07_convgru/README.md`](07_convgru/README.md)).

### Versions and re-runs

**The saved notebook outputs are the reference results;** every number on the slides comes from them. The notebooks
were run on different machines during the project. A re-run on other library versions can differ slightly, usually in
the third decimal, because solvers and multithreaded maths change between versions.

| Notebook | Saved outputs from | Re-run check |
|---|---|---|
| 01 `Convert_Data` | Python 3.14.7 | output CSVs byte-identical |
| 01 `EDA` | Python 3.13.15, the pinned versions | identical |
| 01 `Manual_Pruning` | Python 3.14.7 | on newer libraries, 2 of the 10 CV-check rows move, by up to 0.008 |
| 02 `LogReg` | Python 3.12.1 | on the pinned versions (12 min on 2 CPU cores): the final model is unchanged (C = 0.1, macro recall 0.8607, transitions 0.7824); exploratory cells move in the third decimal, and timings depend on the machine |
| 02 `SVM` | Python 3.13, scikit-learn 1.9.1 | every text output identical to the earlier Python 3.12.1 run |
| 02 `RF` | Python 3.12.1 | not re-run (about 1 h); static check only\* |
| 03 `Viterbi_SVM` | Python 3.13, scikit-learn 1.9.1 | identical to the earlier Python 3.12.1 run; on the pinned versions (11 min on 2 CPU cores, before §6 error analysis was added) also identical, apart from the printed run times |
| 04 `Two_Layer` | Python 3.14, scikit-learn 1.9.1 | identical |
| 05 `Why_Longer_Windows` | Python 3.13.3 | on the pinned versions, 3 cells move in the third decimal (e.g. 68 → 67 mirror pairs); the saved outputs are kept |
| 06 `Window_Tuning_SVM` | Python 3.13.13, numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0 (printed in the notebook) | its saved run already used versions close to the pinned ones; by default it loads its cached nested CV (`RECOMPUTE = False`) |
| 07 `1_ConvGRU_train_evaluate` | trained on a Colab T4 (Python 3.13.16, torch 2.14.1); outputs from the cached runs on a CPU (Python 3.14.6, torch 2.15.0) | re-running retrains every model; the numbers differ by about the seed-to-seed spread |
| 07 `2_ConvGRU_analysis` | Python 3.14.6, torch 2.15.0 | identical, from the saved weights |

\*Static check: the code uses no pandas, numpy, scikit-learn or matplotlib feature that the pinned versions removed.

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
