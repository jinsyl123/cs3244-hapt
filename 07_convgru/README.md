# ConvGRU

A 1D CNN followed by a bidirectional GRU, on raw signal windows. It classifies the 12 HAPT classes (6 basic activities and 6 postural transitions) from the raw accelerometer and gyroscope signals. Each official 2.56 s row is seen with 7.68 s of context, centred on it. Includes tuning, controls, error analysis and explainability, plus the trained weights.

## Architecture

The final setting, used by every run in the results table. Shapes are channels × time steps for a 7.68 s window; at 2.56 and 5.12 s only the number of time steps changes (32 and 64 after the CNN). The GRU runs over the time steps of one window only, never across windows, so the scripted activity order can't leak in. 109,836 parameters in total.

```mermaid
flowchart TD
    W["<b>Input window</b><br/>9 channels × 384 samples: 7.68 s at 50 Hz, centred on one official 2.56 s row<br/>body acceleration xyz · gravity xyz · gyroscope xyz"]
    A["<b>Augmentation</b><br/>3-D rotation up to 15° · amplitude × U(0.9, 1.1) · time-warp × U(0.85, 1.15)"]
    N["<b>Standardise</b> each channel<br/>mean and std of the fitting windows only"]
    subgraph CNN["CNN: local motion patterns · 58,368 parameters"]
        C1["Conv1d 9 → 32, kernel 9 · BatchNorm · ReLU · MaxPool 2<br/>32 × 192"]
        C2["Conv1d 32 → 64, kernel 9 · BatchNorm · ReLU · MaxPool 2<br/>64 × 96"]
        C3["Conv1d 64 → 64, kernel 9 · BatchNorm · ReLU<br/>64 × 96"]
    end
    subgraph RNN["BiGRU: the order of events inside the window · 49,920 parameters"]
        G["Bidirectional GRU, 64 units per direction, 1 layer<br/>96 time steps × 128"]
        M["Mean over the 96 time steps<br/>128"]
    end
    H["Dropout 0.5 · Linear 128 → 12<br/>1,548 parameters"]
    O["<b>12 class scores</b> → softmax<br/>6 basic activities + 6 postural transitions"]
    W -->|training batches| A --> N
    W -->|validation and test| N
    N --> C1 --> C2 --> C3 --> G --> M --> H --> O
```

## Results

Team metric: **macro recall** over the 12 classes. **CV** means 5-fold cross-validation by subject on the 21 training subjects (the team's fixed folds), scored out of fold. **Test** means the 9 test subjects (3,162 official rows), scored once with models retrained on all 21 training subjects. "Seed 0" is the single-seed number; "ensemble" averages 3 seeds.

| Run | Window, training data, signals | Training windows | Macro recall CV / test | Macro-F1 CV / test | Transition macro recall test | Basic / transition macro-F1 test |
|---|---|---|---|---|---|---|
| **1** seed 0 | 7.68 s, dense windows, zero-phase | 23,116 | 0.960 / 0.938 | 0.952 / 0.938 | 0.915 | 0.963 / 0.913 |
| **1** ensemble | | | **0.972 / 0.967** | 0.963 / 0.958 | 0.954 | 0.980 / 0.937 |
| **2** seed 0 | 7.68 s, official rows, causal: the same rows and signals as traditional ML | 7,767 | 0.933 / 0.962 | 0.935 / 0.956 | 0.945 | 0.980 / 0.932 |
| **2** ensemble | | | 0.953 / 0.970 | 0.958 / 0.968 | 0.962 | 0.980 / 0.956 |
| **4** seed 0 | 5.12 s, dense windows, zero-phase | 23,132 | 0.919 / 0.933 | 0.907 / 0.926 | 0.913 | 0.952 / 0.899 |
| **5** seed 0 | 5.12 s, official rows, causal | 7,767 | 0.909 / 0.940 | 0.903 / 0.940 | 0.938 | 0.944 / 0.936 |
| 3 seed 0 | 2.56 s (no context), dense windows | 23,121 | 0.873 / 0.874 | 0.866 / 0.867 | 0.795 | 0.952 / 0.782 |

- **Context is the large effect.** From 2.56 s to 7.68 s, macro recall rises by about 0.09, most of it on the transitions (transition macro recall +0.15).
- **7.68 s beats 5.12 s** by 0.02–0.04, mainly on the transitions.
- **Against the SVM** on the same rows, signals and folds (validation, `06_window_tuning`): +0.05 at 7.68 s (run 2), level at 5.12 s (run 5), and about +0.01 at each model's best window (0.934 vs 0.9205), so not a clear win. See `RESULTS.md`, section 5 and conclusion 3.
- Per-class recall, event-level scores, every seed and every run are in notebook 1 (sections 5–6) and `results/comparison.csv`.
- The full write-up is **`RESULTS.md`**: setup, tuning, results, error analysis, explainability, conclusions.

## Contents

| File | What | Run |
|---|---|---|
| `1_ConvGRU_train_evaluate.ipynb` | data, model, training, tuning (search grid in section 4), main result (run 1), controls (runs 2, 2z, 3, 3b, 4, 5), test set, saving | retrains every model: about 2–2.5 h on a Colab T4 GPU, much longer on a CPU (see Data and re-running) |
| `2_ConvGRU_analysis.ipynb` | error analysis (per class, transition duration, sitting vs standing, phone orientation, confidence, operating threshold) and explainability (permutation importance, context masking, PCA of the learned representation, Grad-CAM, LIME, tilt counterfactual) | about 2 min on CPU, from the saved weights |
| `RESULTS.md` | the full write-up | |
| `results/models/` | 30 trained models (`.pt`), see below | |
| `results/*.csv`, `*.json`, `*.npz` | predictions per official row, tuning tables, chosen hyperparameters, run 1's 0.5 s timelines | |
| `results/runs/` | **not in git:** written by notebook 1 as it trains, one file per finished run, so an interrupted Run all resumes | |

Both notebooks are saved with their outputs.

The prediction CSVs (`convgru384_*`, `run2_causal_*`, `run4_dense_5.12s_*`, `run5_causal_5.12s_*`; `oof` means CV out of fold) keep the official row order (`X_train.txt` / `X_test.txt`), with columns `row, subject_id, exp, centre, y_true, pred, p_1 … p_12`. They can be compared row by row with the traditional models, for example in a significance test.

## Data and re-running

- **Raw HAPT dataset (required):** `data/raw/hapt/`. It is in the repo.
- **Shared code:** the windows, the 5 subject folds and `scores()` come from `../data/rebuilt_windows/dataset_code/` (`window_features.get_nn_windows`). The causal signals of runs 2 and 5 come from `dataset_code/561/hapt561.py`. Every window is built from the raw recordings, so the exported datasets aren't needed.
- **Exported datasets (optional):** when the team's datasets are in `data/rebuilt_windows/` (in the repo), notebook 1 checks that its windows are identical to `convgru/` and `convgru_causal/` there (channels 0–8). They are, on every row.
- **Re-running notebook 1 retrains every model.** The saved outputs, `RESULTS.md` and the written conclusions come from our training run on a Colab T4, so retrained numbers will differ slightly from them: GPU kernels aren't bit-exact, so expect differences of about the seed-to-seed spread (std 0.003–0.007 in CV macro recall, 0.003–0.014 on test). The top tuning candidates tie within that noise, so a retrain can also pick a different, equally good setting. Notebook 2 needs no retraining: it runs from the saved weights in `results/models/`.

**Colab:** put the repo in Google Drive and set `COLAB_FOLDER` in each notebook's first code cell to this folder (default `MyDrive/cs3244-hapt/07_convgru`). Choose a GPU runtime and Run all. Set `CONVGRU_SMOKE=1` for a 10-minute pre-flight run of the training code.

## Setup stated

| | |
|---|---|
| **Channels** | 9 raw signals at 50 Hz: body acceleration xyz, gravity xyz, gyroscope xyz. Zero-phase filtered as in `raw_windows.py`, except runs 2 and 5, which use the 561 features' causal filtering |
| **Window** | 7.68 s (384 samples), centred on each official row (3 official windows wide). Controls at 2.56 and 5.12 s |
| **Training examples** | dense windows every 0.5 s within labelled segments (runs 1, 3, 4), or the official rows only (runs 2, 2z, 3b, 5). Always scored on the official rows |
| **Folds** | the team's 5 fixed subject folds (`window_features.PHASE1_VAL`). Early stopping uses 3 inner-validation subjects drawn from the training folds, never the fold being scored |
| **Context scoring** | the GRU runs over time steps inside one window, never across windows, so the scripted activity order can't leak in. Event scores use a 0.5 s timeline over whole recordings: transitions found, transitions named correctly, false alarms per labelled hour |
| **Model** | 3 conv blocks (kernel 9; 32/64/64 channels; batch norm, ReLU; 2 max-pools) → BiGRU (64 per direction) → mean over steps → dropout 0.5 → 12 classes. 109,836 parameters |
| **Training** | AdamW (lr 1e-3, weight decay 1e-3), batch 64, gradient clipping 1.0. Augmentation on training batches only: rotation up to 15°, amplitude × U(0.9, 1.1), time-warp × U(0.85, 1.15). Per-channel standardisation fitted on the fitting windows only |
| **Tuning** | 7 stages, one hyperparameter group at a time (seed 0, 5 folds each; 19 distinct settings, all within 0.937–0.963 CV macro recall), chosen by CV macro recall with macro-F1 and false alarms per hour as guardrails. The 3 best were confirmed over 3 seeds. The test set was used for no choice |
| **Final models** | retrained on all 21 training subjects for the median best epoch of the fold runs (14 for run 1), for each of 3 seeds |

| Run | Window | Trained on | Signals | Seeds | Question |
|---|---|---|---|---|---|
| 1 | 7.68 s | dense windows | zero-phase | 3 | main result |
| 2 | 7.68 s | official rows | causal (the 561 features' signals) | 3 | strict head-to-head with traditional ML: only the model differs |
| 2z | 7.68 s | official rows | zero-phase | 1 | the effect of filtering (vs run 2) and of dense windows (vs run 1) |
| 3, 3b | 2.56 s | dense / official rows | zero-phase | 1 | no context |
| 4, 5 | 5.12 s | dense / official rows | zero-phase / causal | 3 | the window at which the SVM scores best (`06_window_tuning`) |

## Saved weights

Each `.pt` file in `results/models/` holds the weights (`state`), the per-channel normalisation `mean` / `std` (fitted on training windows only) and the setting (`cfg`).

| Files | Model |
|---|---|
| `run1_final_seed{0,1,2}.pt` | **the final model**: 7.68 s, trained on all 21 training subjects. The 3 seeds form the ensemble |
| `run1_fold{0-4}_seed{0-2}.pt` | run 1's 15 CV models. Fold *f* never saw fold *f*'s held-out subjects, so these explain the out-of-fold predictions |
| `run2_final_seed{0,1,2}.pt`, `run4_…`, `run5_…` | the 3-seed controls |
| `run2z_final_seed0.pt`, `run3_final_seed0.pt`, `run3b_final_seed0.pt` | the single-seed controls |

To predict, use the `ConvGRU` class and `load_model()` from the first code cell of notebook 2 (identical to notebook 1, section 2):
```python
from window_features import get_nn_windows                       # after notebook 2's first cell
X, y, subjects, meta = get_nn_windows(7.68, 'test')               # official test rows: (3162, 9, 384) float32
net, mean, std = load_model('results/models/run1_final_seed0.pt')
prob = torch.softmax(net((torch.as_tensor(X) - mean) / std), 1)    # (3162, 12); column k is class k+1 (raw_windows.NAMES[k])
```