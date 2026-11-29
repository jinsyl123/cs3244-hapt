# ConvGRU on HAPT: results (7.68 s window)

CS3244 project, ConvGRU part (CNN → bidirectional GRU on the raw sensor signals). Results as of 2026-11-29.

- Training, tuning and controls: `1_ConvGRU_train_evaluate.ipynb` (trained on a Colab T4; every number here is from that run. Re-running the notebook retrains every model, so expect small differences, about the seed-to-seed spread: see `README.md`)
- Error analysis and explainability: `2_ConvGRU_analysis.ipynb` (run locally on CPU)
- Saved predictions, tables and models: `results/`

**Team metric: macro recall.** The classes are imbalanced: transitions are 4.5 % of the official rows. A missed transition is the costly error, as in a fall detector. HAPT has no falls, so the six postural transitions stand in for the events we would not want to miss. Macro-F1 and event false alarms per hour are reported alongside as guardrails.

---

## 1. Headline numbers

| | CV (21 training subjects, 7,767 rows) | Test (9 subjects, 3,162 rows, scored once) |
|---|---|---|
| **Run 1: main model** (7.68 s, dense training windows), macro recall, mean ± std over 3 seeds | 0.957 ± 0.005 | 0.954 ± 0.014 |
| Run 1, 3-seed ensemble | **0.972** | **0.967** |
| **Run 2: strict comparison with traditional ML** (7.68 s, official rows only, the traditional models' own causal signals), seed 0 | 0.933 | 0.962 |
| Run 2, 3-seed ensemble | 0.953 | 0.970 |
| Run 3: no context (2.56 s, dense windows), seed 0 | 0.873 | 0.874 |
| Run 4: 5.12 s, dense windows, mean ± std over 3 seeds | 0.916 ± 0.003 | 0.927 ± 0.014 |
| **Run 5: strict comparison with traditional ML at 5.12 s** (official rows, causal signals), seed 0 | 0.909 | 0.940 |
| Run 5, 3-seed ensemble | 0.929 | 0.941 |

**Key findings:**
- **Context is the main effect.** Going from 2.56 s to 7.68 s adds about +0.09 macro recall and +0.15 transition macro recall.
- **The ConvGRU is best at 7.68 s.** Macro recall rises 2.56 → 5.12 → 7.68 s, and 7.68 s beats 5.12 s by 0.02–0.04, mostly on the transitions.
- **Against the SVM on the same rows, signals and folds** (validation only): ahead by 0.05 at 7.68 s, level at 5.12 s. At each model's best window the ConvGRU is about 0.01 ahead (0.934 vs 0.9205), which is not a clear win (section 5, conclusion 3).
- **Hyperparameters matter little.** All 19 tuning settings score 0.937–0.963.
- **The extra training data matters little.** Dense windows vs official rows only changes macro recall by about ±0.01.
- **The filtering method doesn't matter.** Causal vs zero-phase signals shows no consistent difference.

---

## 2. Setup

### Data and splits
- **Input:** raw signals sampled at 50 Hz, 9 channels: body acceleration xyz, gravity xyz and gyroscope xyz. The ConvGRU learns its own features and does not use the 561 features.
- **Window:** 7.68 s (384 samples), the team standard. It is exactly 3 official windows wide, centred on each official row.
- **Training windows:**
  - **Dense:** a window every 0.5 s, labelled by its centre sample. 23,116 windows, 1,847 of them transitions (8.0 %).
  - **Official rows only:** 7,767 windows, 352 transitions (4.5 %).
- **Scoring is always on the official rows**: 7,767 in CV, 3,162 in test. These are the same rows as every other model in the team.
- **Splits:** the official split is 21 training subjects and 9 test subjects, with no overlap.
  - CV uses the team's 5 fixed subject folds (the `fold` column): {0: 6, 14, 19, 25 · 1: 15, 16, 21, 22 · 2: 3, 11, 27, 30 · 3: 7, 8, 23, 26, 29 · 4: 1, 5, 17, 28}.
- **Metrics:**
  - The shared `scores()` gives macro-F1, macro recall, basic macro-F1 (6 activities) and transition macro-F1 (6 transitions).
  - We add transition and basic macro recall, per-class recall, and event-level scores:
    - events found, any type or typed (≥ 50 % overlap)
    - false alarms per labelled hour, on a 0.5 s timeline over every recording

### Model: about 110k parameters (109,836)

| Layer | Output at W = 384 |
|---|---|
| Conv1d(9→32, k = 9) → BatchNorm → ReLU → MaxPool(2) | 32 × 192 |
| Conv1d(32→64, k = 9) → BatchNorm → ReLU → MaxPool(2) | 64 × 96 |
| Conv1d(64→64, k = 9) → BatchNorm → ReLU | 64 × 96 |
| Bidirectional GRU, 64 units per direction, 1 layer | 96 steps × 128 |
| Mean over the 96 steps → Dropout(0.5) → Linear(128→12) | 12 class scores |

- **Conv front-end:** learned local motion detectors. The window becomes 96 steps of 0.08 s, and each step sees about 1.2 s of signal.
- **BiGRU:** reads the steps in order. Its gates decide what to remember, so it can carry "was standing" forward to the movement that follows. It is bidirectional because the label belongs to the window's centre, so evidence from before *and* after is needed.
- **Mean readout:** the class score is exactly the mean of 96 per-step scores, which the analysis notebook uses for explanations.
- **Within one window only:** the GRU never runs across consecutive windows. 20 of the 21 subjects followed the same scripted order of activities, so a model across windows could learn that script, and it would leak.

### Training
- **Optimiser:** AdamW (lr 1e-3, weight decay 1e-3), batch 64, gradient clipping at 1.0.
- **Early stopping on macro recall:** 3 inner-validation subjects are taken from the training folds, never the fold being scored.
  - Dense runs: up to 40 epochs, patience 8.
  - Official-rows runs: up to 120 epochs, patience 24.
- **Scaling:** a per-channel z-score, fitted on the fitting windows of each fold only.
  - The final models use statistics from the 21 training subjects. Test is scaled with the training statistics.
  - Scaling is per channel, not per window, so the absolute gravity level (phone tilt, i.e. posture) is kept.
- **Augmentation** (training batches only, in every run):
  - random 3-D rotation up to 15°, with the same rotation for all three sensor triplets (how the phone sits on the waist)
  - amplitude × U(0.9, 1.1)
  - time-warp × U(0.85, 1.15) around the window centre
- **Final models:** retrained on all 21 training subjects for the median best epoch of the fold runs. They are scored on the test set **once**, after every choice was fixed.

---

## 3. Hyperparameter tuning

**Protocol:**
- A staged search: one group of hyperparameters at a time, the others held at the current best, and the stage winner carries forward.
- 7 stages, seed 0, 5 folds each, selected on pooled CV macro recall.
- **Tie rule:** settings within 0.01 of the stage best (about the seed-to-seed spread) count as tied. Among tied settings, the fewest event false alarms per hour wins: "favour recall, but not at any price."
- The chain winner and the 2 best other settings were then **confirmed over 3 seeds**.

### All tuning runs (seed 0, CV)

| Stage | Setting | Macro recall | Macro-F1 | Transition recall | Events found | False alarms / h | Chosen |
|---|---|---|---|---|---|---|---|
| 1 class weights × dropout | none, 0.3 | 0.956 | 0.947 | 0.954 | 0.984 | 4.4 | |
| | none, 0.5 | 0.960 | 0.952 | 0.962 | 0.968 | 4.0 | |
| | sqrt, 0.3 | 0.963 | 0.948 | 0.962 | 0.988 | 10.3 | |
| | sqrt, 0.5 | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | balanced, 0.3 | 0.948 | 0.924 | 0.954 | 0.976 | 10.9 | |
| | balanced, 0.5 | 0.952 | 0.932 | 0.952 | 0.976 | 8.7 | |
| 2a GRU hidden × layers | 32 × 1 | 0.945 | 0.944 | 0.937 | 0.972 | 4.0 | |
| | 32 × 2 | 0.953 | 0.923 | 0.944 | 0.968 | 8.7 | |
| | 64 × 1 | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | 64 × 2 | 0.946 | 0.931 | 0.938 | 0.984 | 5.0 | |
| | 128 × 1 | 0.956 | 0.933 | 0.963 | 0.988 | 10.9 | |
| | 128 × 2 | 0.952 | 0.939 | 0.950 | 0.996 | 8.1 | |
| 2b conv width | narrow (32/64/64) | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | wide (64/128/128) | 0.954 | 0.941 | 0.941 | 0.980 | 3.4 | |
| 3a learning rate | 3e-4 | 0.945 | 0.938 | 0.928 | 0.976 | 5.3 | |
| | 1e-3 | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | 3e-3 | 0.959 | 0.933 | 0.967 | 0.984 | 11.8 | |
| 3b weight decay | 1e-4 | 0.957 | 0.936 | 0.955 | 0.968 | 8.1 | |
| | 1e-3 | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | 1e-2 | 0.950 | 0.935 | 0.939 | 0.976 | 5.6 | |
| 4a max rotation | 0° | 0.941 | 0.928 | 0.944 | 0.964 | 7.5 | |
| | 5° | 0.937 | 0.921 | 0.943 | 0.968 | 6.8 | |
| | 15° | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| 4b time-warp | on | 0.953 | 0.954 | 0.956 | 0.980 | 3.4 | ✓ |
| | off | 0.952 | 0.949 | 0.954 | 0.960 | 5.0 | |

### Confirmation over 3 seeds (CV, mean ± std)

| Setting | Macro recall | Macro-F1 | False alarms / h | Chosen |
|---|---|---|---|---|
| sqrt weights, dropout 0.5 (chain winner) | 0.954 ± 0.003 | 0.938 ± 0.014 | 9.4 | |
| sqrt weights, dropout 0.3 | 0.957 ± 0.006 | 0.941 ± 0.008 | 7.9 | |
| **no weights, dropout 0.5** | **0.957 ± 0.005** | **0.946 ± 0.007** | **6.4** | ✓ (tied on recall; fewest false alarms) |

### Final hyperparameters

| Hyperparameter | Chosen | Values tried | Spread of macro recall in its stage |
|---|---|---|---|
| Class weights | none | none / sqrt / balanced | 0.014 |
| Dropout | 0.5 | 0.3 / 0.5 | 0.014 |
| GRU hidden units × layers | 64 × 1 (bidirectional) | 32 / 64 / 128 × 1 / 2 | 0.011 |
| Conv width | narrow (32/64/64) | narrow / wide | 0.001 |
| Learning rate | 1e-3 | 3e-4 / 1e-3 / 3e-3 | 0.014 |
| Weight decay | 1e-3 | 1e-4 / 1e-3 / 1e-2 | 0.007 |
| Max rotation (augmentation) | 15° | 0 / 5 / 15° | 0.016 |
| Time-warp (augmentation) | on | on / off | 0.001 |
| Window | 7.68 s | fixed (team standard; varied by the controls) | – |
| Readout | mean over steps | fixed (beat the centre step at 8 s) | – |
| Epochs (final models) | 14 | early stopping (median best epoch) | – |

### What tuning showed
- **The model is robust.** All 19 settings fall in 0.937–0.963, and stage spreads are 0.001–0.016, about 1–3 × the seed-to-seed std. Performance comes from the input (context), not from lucky hyperparameters.
- **Balanced class weights** do not raise recall, but they cost macro-F1 (0.924 / 0.932) through more false alarms. A plausible reason: the dense windows already over-sample transitions.
- **Rotation augmentation is the one consistent effect** (0°: 0.941, 5°: 0.937, 15°: 0.953). It also **refutes a hypothesis**: that ±15° rotations blur the small tilt between sitting and standing.
  - SITTING/STANDING errors: 357 at 0°, 417 at 5°, 316 at 15°.
  - Walking rows called a transition: 22 without rotation, 2 with it.
- **Caveats:**
  - A one-group-at-a-time search can miss interactions.
  - Choosing among about 20 settings on the same folds makes CV slightly optimistic.
  - The test set is the honest number, and it agrees with CV for run 1: 0.954 vs 0.957.

---

## 4. Run 1: main result (7.68 s, dense windows, 3 seeds)

### Cross-validation (7,767 official rows, 250 transition events)

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std | 3-seed ensemble |
|---|---|---|---|---|---|
| **Macro recall** | 0.960 | 0.960 | 0.951 | **0.957 ± 0.005** | **0.972** |
| Macro-F1 | 0.952 | 0.948 | 0.938 | 0.946 ± 0.007 | 0.963 |
| Transition macro recall | 0.962 | 0.954 | 0.944 | 0.953 ± 0.009 | 0.976 |
| Transition macro-F1 | 0.944 | 0.929 | 0.914 | 0.929 ± 0.015 | 0.956 |
| Basic macro recall | 0.959 | 0.965 | 0.959 | 0.961 ± 0.004 | 0.967 |
| Events found (any type) | 0.968 | 0.964 | 0.968 | 0.967 | 0.980 |
| Events found and named (typed) | 0.956 | 0.952 | 0.924 | 0.944 | 0.968 |
| False alarms / labelled hour | 4.0 | 7.5 | 7.8 | 6.4 ± 2.1 | 3.1 |

### Test (3,162 official rows, 108 transition events, once)

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std | 3-seed ensemble |
|---|---|---|---|---|---|
| **Macro recall** | 0.938 | 0.961 | 0.964 | **0.954 ± 0.014** | **0.967** |
| Macro-F1 | 0.938 | 0.951 | 0.954 | 0.947 ± 0.008 | 0.958 |
| Transition macro recall | 0.915 | 0.950 | 0.959 | 0.941 ± 0.023 | 0.954 |
| Transition macro-F1 | 0.913 | 0.929 | 0.938 | 0.927 ± 0.013 | 0.937 |
| Basic macro recall | 0.962 | 0.973 | 0.968 | 0.968 ± 0.005 | 0.980 |
| Events found (any type) | 0.935 | 0.917 | 0.981 | 0.944 | 0.954 |
| Events found and named (typed) | 0.917 | 0.907 | 0.963 | 0.929 | 0.944 |
| False alarms / labelled hour | 6.1 | 3.0 | 2.3 | 3.8 ± 2.0 | 0.76 |

Test agrees with CV (0.954 vs 0.957), so model selection did not overfit. Seed 0 is the weakest test seed: single-seed numbers carry about ±0.015 of noise, and the ensemble is the stable estimate.

### Per-class recall (3-seed ensemble)

| Class | CV | Test |
|---|---|---|
| WALKING | 0.997 | 0.982 |
| WALKING_UPSTAIRS | 0.977 | 1.000 |
| WALKING_DOWNSTAIRS | 1.000 | 1.000 |
| **SITTING** | **0.874** | **0.898** |
| STANDING | 0.959 | 1.000 |
| LAYING | 0.999 | 1.000 |
| STAND_TO_SIT | 1.000 | 0.957 |
| SIT_TO_STAND | 1.000 | 1.000 |
| SIT_TO_LIE | 0.960 | 0.969 |
| LIE_TO_SIT | 0.967 | 0.960 |
| **STAND_TO_LIE** | 0.967 | **0.837** |
| LIE_TO_STAND | 0.965 | 1.000 |

### Errors on the official rows (ensemble)

| | Transition rows correct | Wrong transition type | Missed (called a basic activity) | Basic rows called a transition |
|---|---|---|---|---|
| CV | 342 of 352 | 7 | 3 | 26 |
| Test | 155 of 166 | 9 | 2 | 2 |

**Main confusions:**
- SITTING → STANDING: 148 rows in CV (59 the other way); 50 on test (none the other way).
- In CV, 21 WALKING_UPSTAIRS rows are called STAND_TO_LIE, all from subject 16.
- On test, 9 WALKING rows are called WALKING_DOWNSTAIRS (subject 10), and 5 STAND_TO_LIE rows are called SIT_TO_LIE.

### Test events missed or misnamed (6 of 108, ensemble)

| Subject | True event | Duration | Result |
|---|---|---|---|
| 9 | STAND_TO_SIT | 2.36 s | not found |
| 9 | STAND_TO_SIT | 2.64 s | not found |
| 10 | STAND_TO_SIT | 2.24 s | not found |
| 10 | SIT_TO_STAND | 1.56 s | not found |
| 10 | STAND_TO_LIE | 3.06 s | found, named SIT_TO_LIE |
| 24 | STAND_TO_LIE | 9.88 s (longer than the window) | not found |

The misses sit at both ends of the duration range. Over the test events, the ensemble raises **1 false alarm in 1.32 labelled hours**.

---

## 5. Controls and the team comparison

| Run | Window | Signals | Trained on | Question it answers |
|---|---|---|---|---|
| 1 | 7.68 s | zero-phase | dense windows | main result |
| **2** | 7.68 s | **causal** (the traditional models' own signals, `convgru_causal/` channels 0–8) | official rows only | **strict head-to-head with traditional ML:** same rows, signals, windows and folds, so only the model differs |
| 2z | 7.68 s | zero-phase | official rows only | does the gain come from the extra dense windows? |
| 3 | 2.56 s | zero-phase | dense windows | no-context score |
| 3b | 2.56 s | zero-phase | official rows only | no-context score on the official rows |
| 4 | 5.12 s | zero-phase | dense windows | run 1 at 5.12 s: the window curve 2.56 → 5.12 → 7.68 s |
| **5** | 5.12 s | **causal** | official rows only | **strict head-to-head with traditional ML at 5.12 s**, the window at which the SVM scores best (`06_window_tuning`) |

Every run uses the setting tuned at 7.68 s with no re-tuning, the team folds, `scores()` and augmentation. Runs 1, 2, 4 and 5 have 3 seeds; the others seed 0 only.

### Team table (shared `scores()`)

| Run | Training windows | CV macro-F1 | CV macro recall | CV basic F1 | CV transition F1 | Test macro-F1 | Test macro recall | Test basic F1 | Test transition F1 |
|---|---|---|---|---|---|---|---|---|---|
| 1: 7.68 s dense, seed 0 | 23,116 (1,847 transitions) | 0.952 | 0.960 | 0.960 | 0.944 | 0.938 | 0.938 | 0.963 | 0.913 |
| 1: 7.68 s dense, 3-seed ensemble | 23,116 | 0.963 | 0.972 | 0.970 | 0.956 | 0.958 | 0.967 | 0.980 | 0.937 |
| **2: 7.68 s rows, causal, seed 0** | **7,767 (352 transitions)** | **0.935** | **0.933** | **0.951** | **0.919** | **0.956** | **0.962** | **0.980** | **0.932** |
| 2: 7.68 s rows, causal, 3-seed ensemble | 7,767 | 0.958 | 0.953 | 0.968 | 0.948 | 0.968 | 0.970 | 0.980 | 0.956 |
| 2z: 7.68 s rows, zero-phase, seed 0 | 7,767 | 0.943 | 0.949 | 0.952 | 0.934 | 0.954 | 0.951 | 0.985 | 0.924 |
| 3: 2.56 s dense, seed 0 | 23,121 (1,847 transitions) | 0.866 | 0.873 | 0.931 | 0.800 | 0.867 | 0.874 | 0.952 | 0.782 |
| 3b: 2.56 s rows, seed 0 | 7,767 | 0.862 | 0.861 | 0.930 | 0.793 | 0.851 | 0.860 | 0.965 | 0.737 |
| 4: 5.12 s dense, seed 0 | 23,132 (1,841 transitions) | 0.907 | 0.919 | 0.939 | 0.875 | 0.926 | 0.933 | 0.952 | 0.899 |
| 4: 5.12 s dense, 3-seed ensemble | 23,132 | 0.917 | 0.923 | 0.954 | 0.879 | 0.949 | 0.949 | 0.965 | 0.933 |
| **5: 5.12 s rows, causal, seed 0** | **7,767 (352 transitions)** | **0.903** | **0.909** | **0.949** | **0.856** | **0.940** | **0.940** | **0.944** | **0.936** |
| 5: 5.12 s rows, causal, 3-seed ensemble | 7,767 | 0.930 | 0.929 | 0.958 | 0.901 | 0.945 | 0.941 | 0.960 | 0.930 |
| *SVM (RBF, 561 features), 5.12 s, before Viterbi: `06_window_tuning` §3, mean over the 5 folds* | *7,767 (352 transitions)* | *0.9200* | *0.9205* | – | *0.8864* | *not scored* | | | |
| *SVM (RBF, 561 features), 7.68 s, before Viterbi: same source* | *7,767* | *0.8910* | *0.8862* | – | *0.8325* | *not scored* | | | |

The SVM rows are the RBF SVM (C = 30, γ = 0.01) on the 561 features rebuilt at each window, with `06_window_tuning`'s nested CV (pruning and scaling redone inside each fold): the same 7,767 rows, causal signals and folds as runs 2 and 5. The numbers are as 06 prints them: the mean over the 5 folds, to 4 decimals. 06 does not report basic F1 and has no test score (it is validation only). The ConvGRU rows pool all out-of-fold rows instead. Pooled the same way with `scores()`, the SVM's cached predictions give 0.918 (5.12 s) and 0.881 (7.68 s) macro recall, so the aggregation does not change the comparison. With Viterbi (L = 2), the SVM reaches 0.9339 at 5.12 s and 0.9025 at 7.68 s.

### Transition and event detail

| Run | CV transition recall | CV events found | CV events typed | CV false alarms / h | Test transition recall | Test events found | Test events typed | Test false alarms / h |
|---|---|---|---|---|---|---|---|---|
| 1, seed 0 | 0.962 | 0.968 | 0.956 | 4.0 | 0.915 | 0.935 | 0.917 | 6.1 |
| 1, ensemble | 0.976 | 0.980 | 0.968 | 3.1 | 0.954 | 0.954 | 0.944 | 0.76 |
| 2, seed 0 | 0.915 | 0.944 | 0.928 | 4.4 | 0.945 | 0.944 | 0.917 | 3.8 |
| 2, ensemble | 0.937 | 0.940 | 0.924 | 4.4 | 0.962 | 0.944 | 0.944 | 3.8 |
| 2z, seed 0 | 0.947 | 0.956 | 0.936 | 9.3 | 0.916 | 0.935 | 0.926 | 0.0 |
| 3, seed 0 | 0.815 | 0.868 | 0.800 | 14.6 | 0.795 | 0.787 | 0.722 | 5.3 |
| 3b, seed 0 | 0.790 | 0.756 | 0.700 | 11.2 | 0.755 | 0.731 | 0.630 | 7.6 |
| 4, seed 0 | 0.899 | 0.944 | 0.904 | 8.4 | 0.913 | 0.907 | 0.870 | 3.8 |
| 4, ensemble | 0.892 | 0.952 | 0.916 | 5.3 | 0.931 | 0.926 | 0.907 | 2.3 |
| 5, seed 0 | 0.868 | 0.936 | 0.900 | 7.2 | 0.938 | 0.935 | 0.898 | 6.1 |
| 5, ensemble | 0.900 | 0.940 | 0.912 | 3.7 | 0.923 | 0.954 | 0.907 | 6.8 |

### Context vs training data (zero-phase, seed 0; CV macro recall / CV transition macro recall)

| | Official rows only (7,767) | Dense windows (about 23,100) |
|---|---|---|
| **2.56 s** (no context) | 0.861 / 0.790 (run 3b) | 0.873 / 0.815 (run 3) |
| **7.68 s** | 0.949 / 0.947 (run 2z) | 0.960 / 0.962 (run 1) |

- **Context is the large effect.** 2.56 s → 7.68 s gives about +0.09 macro recall and +0.15 transition macro recall, with either training set, in CV and on test. Events found rise from 0.76–0.87 to 0.96–0.97.
- **Dense windows help a little at most:** +0.011 in CV, with fewer false alarms (4.0 vs 9.3 per hour). On test the sign flips (0.938 vs 0.951).

### Run 2 in detail: the benchmark against traditional ML (3 seeds; final models 29 epochs)

| | Seed 0 | Seed 1 | Seed 2 | Mean ± std | 3-seed ensemble |
|---|---|---|---|---|---|
| CV macro recall | 0.933 | 0.927 | 0.940 | 0.934 ± 0.007 | 0.953 |
| CV macro-F1 | 0.935 | 0.934 | 0.929 | 0.933 ± 0.003 | 0.958 |
| **Test macro recall** | **0.962** | 0.957 | 0.956 | 0.958 ± 0.003 | **0.970** |
| Test macro-F1 | 0.956 | 0.962 | 0.955 | 0.958 ± 0.004 | 0.968 |
| Test transition macro-F1 | 0.932 | 0.968 | 0.923 | 0.941 ± 0.024 | 0.956 |
| Test false alarms / h | 3.8 | 0.0 | 4.5 | 2.8 ± 2.4 | 3.8 |

Test per-class recall (ensemble): every class is at least 0.927, except **STAND_TO_LIE (0.878)**; SITTING is 0.927. Of the 166 test transition rows, 157 are correct, 6 have the wrong type and 3 are missed; 3 basic rows are called transitions.

- **Causal vs zero-phase signals** (run 2 vs run 2z, same rows and model): CV −0.016, test +0.011.
  - The sign flips, and both gaps are within 1–2 seed std, so there is no consistent effect, even though the setting was tuned on the zero-phase signals.
  - The result does not depend on our filtering choice.
- **Against run 1:** run 1 is ahead in CV (ensemble 0.972 vs 0.953) and level on test (0.967 vs 0.970).
- **Test is above CV for run 2** (all 3 seeds: 0.956–0.962 vs 0.927–0.940). Nothing was chosen on test, so this is subject-sampling noise from the 9 test people. Report both.
- **Against the SVM at 7.68 s** (team table above; CV, before Viterbi): 0.8862 macro recall and 0.8222 transition macro recall, against 0.934 and 0.910 for run 2's seed mean. At 2.56 s, run 3b is the closest ConvGRU number, but it uses zero-phase signals; a causal 2.56 s run was not requested.

### Window length: 5.12 s vs 7.68 s (runs 4 and 5, 3 seeds each)

Macro recall: seed 0 / mean ± std over seeds / 3-seed ensemble.

| Window | Training data, signals | CV | Test |
|---|---|---|---|
| 2.56 s | official rows, zero-phase (run 3b) | 0.861 / 1 seed / – | 0.860 / 1 seed / – |
| 2.56 s | dense, zero-phase (run 3) | 0.873 / 1 seed / – | 0.874 / 1 seed / – |
| 5.12 s | official rows, causal (run 5) | 0.909 / 0.916 ± 0.007 / 0.929 | 0.940 / 0.928 ± 0.010 / 0.941 |
| 5.12 s | dense, zero-phase (run 4) | 0.919 / 0.916 ± 0.003 / 0.923 | 0.933 / 0.927 ± 0.014 / 0.949 |
| 7.68 s | official rows, causal (run 2) | 0.933 / 0.934 ± 0.007 / 0.953 | 0.962 / 0.958 ± 0.003 / 0.970 |
| 7.68 s | official rows, zero-phase (run 2z) | 0.949 / 1 seed / – | 0.951 / 1 seed / – |
| 7.68 s | dense, zero-phase (run 1) | 0.960 / 0.957 ± 0.005 / 0.972 | 0.938 / 0.954 ± 0.014 / 0.967 |

Transition macro recall (mean over 3 seeds):

| | CV, 5.12 s | CV, 7.68 s | Test, 5.12 s | Test, 7.68 s |
|---|---|---|---|---|
| Causal official rows (runs 5, 2) | 0.882 ± 0.012 | 0.910 ± 0.015 | 0.907 ± 0.027 | 0.943 ± 0.017 |
| Dense, zero-phase (runs 4, 1) | 0.889 ± 0.010 | 0.953 ± 0.009 | 0.897 ± 0.033 | 0.941 ± 0.023 |

- **For the ConvGRU, longer is better up to 7.68 s.**
  - The 5.12 → 7.68 s gain is 0.02–0.04 macro recall, several times the seed-to-seed std (0.003–0.014).
  - It holds for both training sets, in CV and on test.
- **The shorter window costs mostly transitions.** Wrong-type transition rows on test rise from 6–9 (7.68 s ensembles) to 12 (both 5.12 s ensembles). That is what the masking experiment predicts (section 7) when less of the posture before and after the movement is in view.
- **Why this differs from the SVM**, which scores best at 5.12 s (0.9205, against 0.8862 at 7.68 s):
  - The 561 features summarise the whole window, so extra neighbouring activity blurs them.
  - The ConvGRU keeps the time order and reads the posture before and after the movement.
- **At 5.12 s, dense windows and official rows tie** (CV 0.916 both).
- **Run 5's test false alarms are higher than run 2's** (seed mean 11.4 vs 2.8 per labelled hour).
- **Caveat:** the setting was tuned at 7.68 s. Tuning moved the score by only about 0.01, less than the gap between windows. Windows longer than 7.68 s were not tried.

---

## 6. Error analysis: where the model fails

All numbers below are for the 3-seed ensemble of run 1.

- **Few transition rows are wrong:** 10 of 352 in CV, 11 of 166 on test. The weakest classes are SITTING (0.874 CV / 0.898 test) and STAND_TO_LIE on test (0.837).
- **Wrong names always swap one end of the movement.** Every wrong-type transition is the partner that shares one posture:
  - STAND_TO_LIE ↔ SIT_TO_LIE (same end posture)
  - LIE_TO_SIT ↔ LIE_TO_STAND (same start posture)

  The model recognises the movement; what it gets wrong is the posture at the other end.
- **Missed events sit at the extremes of duration.**

  | Event duration | ≤ 2.5 s | 2.5–3.5 s | 3.5–5.5 s | 5.5–7.68 s | > 7.68 s (longer than the window) |
  |---|---|---|---|---|---|
  | Events found (CV + test) | 0.90 | 0.98 | 1.00 | 0.92 | 0.67 (3 events) |

  Of the 10 events not found, 6 are among the shortest of their class, 3 among the longest, and 1 is of middle length.
- **Sitting vs standing is a between-person problem.**
  - The errors run one way: in 9 of the 10 subjects with the most such errors, every error is sitting called standing.
  - Phone tilt differs by only about 21° between average sitting and average standing.
  - Recordings where a person's own sitting and standing tilts are closest have about twice the error rate: 8.5 % at ≤ 15° vs 4.7 % above 25° (Spearman ρ = −0.38, p = 0.003, 60 recordings).
  - The rotation sweep (section 3) shows that augmentation is not the cause.
- **Walking errors come from unusual phone orientation.** The three recordings with the most walking errors have the 2nd, 4th and 1st most unusual orientation of all 61 recordings (19–23° from average). They contain:
  - all 21 WALKING_UPSTAIRS → STAND_TO_LIE rows (subject 16)
  - the 9 test WALKING → WALKING_DOWNSTAIRS rows (subject 10)
- **The model knows when it is unsure.**
  - Wrong rows have a mean top probability of 0.70 (CV) and 0.59 (test), against 0.97–0.98 for correct rows.
  - Only 37 of 263 wrong CV rows, and 4 of 72 wrong test rows, are above 0.9. Low-confidence predictions could be flagged.
- **Operating point.**
  - The cost-minimising threshold on P(any transition), with a miss weighing 5 × a false alarm, is τ = 0.5. That is close to the default: test events found go 0.954 → 0.963 at the same 0.76 false alarms per hour.
  - Lowering τ further finds no more events and only multiplies false alarms (4 → 21 per hour).
  - So the misses are not near misses: they need more information, not a lower threshold.

---

## 7. Explainability: what the model relies on

- **Sensors (permutation importance, out of fold).** Shuffling one sensor group between windows gives these drops in recall:

  | Sensor group | Drop in recall |
  |---|---|
  | Gyroscope | −0.56 macro, −0.81 transition |
  | Gravity | −0.82 LAYING; −0.42 to −0.73 for the lying transitions |
  | Body acceleration | up to −0.85 WALKING_DOWNSTAIRS |

  This matches the physics: rotation identifies a posture change, gravity the posture, body acceleration the gait.
- **Context (masking the 2.56 s before or after the official window).**
  - Masking both sides costs −0.32 transition macro recall, against 0.00–0.12 for the static postures.
  - Masking *before* confuses exactly the pairs that share the end posture (SIT_TO_LIE ↔ STAND_TO_LIE, 33 rows).
  - Masking *after* confuses the pairs that share the start posture (LIE_TO_STAND ↔ LIE_TO_SIT, 35 rows).
  - This is **direct evidence that the model reads the posture before and after a transition from the context**: the mechanism behind the gain from longer windows.
- **The learned representation (PCA of the embedding).**
  - Two components hold 60 % of the variance.
  - Lying, walking and the transitions separate, and each transition sits between the two postures it connects.
  - SITTING and STANDING share one region, which is where the misclassified rows are.
- **Case studies** (Grad-CAM 1D, per-step evidence, LIME, a tilt counterfactual):
  1. **The 9.9 s STAND_TO_LIE** is called SIT_TO_LIE (P = 0.83). The window lies inside the movement, so "from standing" is out of view.
     - Evidence peaks during the lying-down part.
     - LIME (R² = 0.73) weights the gyroscope from −2 to +1 s.
     - A longer, or second, time scale would be needed.
  2. **The 1.56 s SIT_TO_STAND is missed.** The movement fills 1.56 of 7.68 s, and the mean readout dilutes it, so SITTING wins.
     - Its transition probability peaks about 1 s late.
     - A centre-weighted or attention readout could help short events.
  3. **Sitting called standing (subject 21).** The model is correct (P ≈ 1) while the preceding STAND_TO_SIT is in the window, then switches to STANDING (P ≈ 0.75) once it leaves.
     - The window is only about 6° of tilt from the decision boundary.
     - Carrying the posture state across windows would fix the whole segment.
  4. **Stair walking called STAND_TO_LIE (subject 16, P = 0.93).** The evidence is spread over the whole window, which fits a recording-level cause: the phone orientation is 21° off average, beyond the ±15° augmentation.

**Caveats:**
- Importance and masking use the seed-0 fold models.
- Masking holds the signal flat, which is an unnatural input.
- Explanations show what the model used, not what is physically true.
- The case studies are single, automatically picked examples.

---

## 8. Conclusions

1. **The ConvGRU reaches 0.957 CV / 0.954 test macro recall** (mean of 3 seeds; 0.972 / 0.967 for the 3-seed ensemble). It finds 95–98 % of transition events at about 1–6 false alarms per labelled hour.
2. **The gain comes from context.**
   - 2.56 s → 7.68 s gives +0.09 macro recall and +0.15 transition recall.
   - Masking shows the model uses the posture before and after each movement.
   - Hyperparameters, dense training windows and the filtering method each move the score by about 0.01.
3. **Against the SVM on the same rows, signals and folds** (validation only; ConvGRU runs 2 and 5, mean ± std over 3 seeds; SVM from `06_window_tuning` §3, before Viterbi):

   | Window | ConvGRU macro recall (transitions) | SVM macro recall (transitions) | ConvGRU − SVM |
   |---|---|---|---|
   | 7.68 s | 0.934 ± 0.007 (0.910) | 0.8862 (0.8222) | +0.048 |
   | 5.12 s | 0.916 ± 0.007 (0.882) | 0.9205 (0.8865) | −0.005 |

   - Each at its best window, the ConvGRU is about 0.01 ahead (0.934 at 7.68 s vs 0.9205 at 5.12 s), about 2 seed std. With Viterbi smoothing (L = 2, which leans on HAPT's fixed activity order), the SVM reaches 0.934 at 5.12 s, level with the ConvGRU.
   - So the ConvGRU is **not clearly better** than the SVM. What it adds is that it can use the longer window (conclusion 4).
   - The rows, signals and folds are the same, so the gap is not due to our filtering or our extra training windows. The set-ups still differ: the ConvGRU uses augmentation and is averaged over 3 seeds; the SVM is one deterministic fit. The SVM has no test score; on test, runs 2 and 5 score 0.958 ± 0.003 and 0.928 ± 0.010.
4. **The best window differs by model family.** The ConvGRU improves up to 7.68 s (0.02–0.04 over 5.12 s), while the SVM peaks at 5.12 s (0.9205 vs 0.8862 at 7.68 s). Learned, order-aware features can use context that window-wide summary statistics blur.
5. **The remaining errors are understood:**
   - sitting vs standing (between-person posture)
   - the start or end posture of a transition out of view (very long events)
   - very short events diluted by the mean readout
   - unusual phone orientation

### What is not established
- Whether a window longer than 7.68 s would help further, in particular the longest transitions. 2.56, 5.12 and 7.68 s were tried; longer windows were not.
- Exactly why sitting and standing overlap. Between-person posture is the leading explanation.
- **This is an offline result:** a centred 7.68 s window looks 3.84 s ahead, so a live system would lag by about 4 s.

### Ideas the findings point to (not implemented)
- Carry the posture state across windows: for example an HMM restricted to physically possible transitions, not the scripted activity order.
- A centre-weighted or attention readout, for short transitions.
- A longer or second window, for long transitions.
- Calibrate each recording to the wearer's upright orientation.
- Flag low-confidence predictions.

---

## 9. Files

| File | Contents |
|---|---|
| `1_ConvGRU_train_evaluate.ipynb` | data, model, training, tuning, runs 1 / 2 / 2z / 3 / 3b / 4 / 5, conclusions (trained on Colab; outputs re-executed from the run cache) |
| `2_ConvGRU_analysis.ipynb` | error analysis and explainability (executed on CPU) |
| `results/comparison.csv` | all runs, CV and test, every metric |
| `results/tuning_runs.csv`, `confirmation.csv`, `hyperparameters.json` | tuning record and chosen setting |
| `results/convgru384_{oof,test}.csv` | run 1 ensemble probabilities per official row |
| `results/run2_causal_{oof,test}.csv`, `run5_causal_5.12s_{oof,test}.csv`, `run4_dense_5.12s_{oof,test}.csv` | runs 2, 5 and 4: ensemble probabilities per official row (for a significance test against traditional ML) |
| `results/controls_{oof,test}.csv` | predicted class of every run, side by side |
| `results/convgru384_test_events.csv`, `timelines_run1.npz` | event-level results and 0.5 s timelines |
| `results/models/*.pt` | run 1 (15 fold models + 3 final), runs 2, 4 and 5 (3 final each), 2z, 3, 3b; load with `torch.load(..., weights_only=True)` |
| `results/runs/*.pkl` | not in git: written by the notebook as it trains, one file per finished run, so an interrupted run resumes |
