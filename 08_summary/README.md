# Summary: Key Findings & Conclusion

The last two slides combine results from the other folders. This folder holds the one figure drawn for them and
lists every number on those slides with the file it comes from. Nothing here re-runs a model: each number is
computed in 05, 06 or 07.

Validation = 5-fold CV grouped by subject on the 21 training subjects. Test = the 9 test subjects, scored once.

## Contents

| File | What | Run |
|---|---|---|
| `gain_figure.py` | Key Findings chart: for each model, an arrow from its 2.56 s (official) window to its best window (SVM 5.12 s, ConvGRU 7.68 s), labelled with both values and the gain, for all 12 classes and for transitions. Plots the fixed numbers below; runs no models | `python gain_figure.py` |
| `figures/fig_gain.png` | The chart on the Key Findings slide | written by `gain_figure.py` |

## Key Findings & Limitations

| Number | Source |
|---|---|
| Chart, SVM: macro recall 0.851 → 0.921, transitions 0.754 → 0.887 (2.56 → 5.12 s) | [`06_window_tuning/Window_Tuning_SVM.ipynb`](../06_window_tuning/Window_Tuning_SVM.ipynb) §3 |
| Chart, ConvGRU: macro recall 0.861 → 0.934, transitions 0.790 → 0.910 (2.56 s run 3b, 1 seed → 7.68 s run 2, mean of 3 seeds) | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md) |
| 4.5% transition rows, 23–90 windows per transition class, 21 + 9 people | [`data/rebuilt_windows/traditional_ml_561/`](../data/rebuilt_windows/traditional_ml_561) (see [`05_temporal_windows/README.md`](../05_temporal_windows/README.md)) |
| 36% of 7.68 s transition windows are mostly neighbouring activities (55.2% own, 41.3% neighbours) | [`05_temporal_windows/Why_Longer_Windows.ipynb`](../05_temporal_windows/Why_Longer_Windows.ipynb) §3 (`context_shares`) |
| HAPT follows a fixed script (20 of 21 training subjects in the same order) | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md) |
| A centred 7.68 s window looks 3.84 s ahead; Viterbi (L = 2) waits 2.56 s | [`06_window_tuning/Window_Tuning_SVM.ipynb`](../06_window_tuning/Window_Tuning_SVM.ipynb) §3, extra-delay column |
| SVM settings (C = 30, γ = 0.01) kept from 2.56 s; re-tuning per window changed macro recall by ≤ 0.0075, 5.12 s still best | [`06_window_tuning/Window_Tuning_SVM.ipynb`](../06_window_tuning/Window_Tuning_SVM.ipynb) §0, assumption 2 |
| Compute: ConvGRU retraining about 2–2.5 h on a Colab T4 GPU, 19 settings tuned, best confirmed over 3 seeds | [`07_convgru/README.md`](../07_convgru/README.md) |
| Compute: one fit of the final pruned RBF SVM 8.97 s on a CPU (machine not recorded) | [`02_baselines/SVM.ipynb`](../02_baselines/SVM.ipynb) §10.1 |

## Conclusion

| Number | Source |
|---|---|
| Transition recall: SVM 0.75 → 0.89 (2.56 → 5.12 s), ConvGRU 0.79 → 0.91 (2.56 → 7.68 s) | as the chart above |
| Overlap: +0.070 window alone, +0.062 Viterbi alone, +0.084 both (SVM) | [`06_window_tuning/Window_Tuning_SVM.ipynb`](../06_window_tuning/Window_Tuning_SVM.ipynb) §3.4 |
| SVM alone peaks at 5.12 s (0.921 vs 0.886 at 7.68 s); with Viterbi, 5.12 vs 2.56 s is +0.021, interval [−0.004, +0.042], not significant | [`06_window_tuning/Window_Tuning_SVM.ipynb`](../06_window_tuning/Window_Tuning_SVM.ipynb) §3, §3.4 |
| Best ConvGRU (run 1, dense windows + augmentation): 0.957 ± 0.005 validation, 0.954 ± 0.014 test, mean over 3 seeds | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md) |
| Transition events found by duration: 0.90 at ≤ 2.5 s, 2 of 3 beyond 7.68 s | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md), [`07_convgru/2_ConvGRU_analysis.ipynb`](../07_convgru/2_ConvGRU_analysis.ipynb) §4b |
| Subject 16's phone orientation about 21° off average, beyond the 15° augmentation | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md) |
| About 20 settings tried on the same folds, so validation is slightly optimistic; test is 9 people | [`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md) |

## Caveats

- **Each model is compared with itself.** Across families the set-ups differ (the ConvGRU uses augmentation and 3 seeds;
  the SVM uses rebuilt features and one deterministic fit), so the chart does not say which family wins.
- **The ConvGRU arrow is conservative.** Its 2.56 s point (run 3b) uses zero-phase signals and its 7.68 s point (run 2)
  uses causal signals, the filtering of the SVM's features. Like for like (run 3b → run 2z, both zero-phase) the gain is
  larger: 0.861 → 0.949, transitions 0.790 → 0.947 ([`07_convgru/RESULTS.md`](../07_convgru/RESULTS.md)).
- **Windows beyond 7.68 s were not tried** for either model.
