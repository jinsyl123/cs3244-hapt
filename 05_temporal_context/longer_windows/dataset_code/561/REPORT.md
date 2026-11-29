# Recreated 561 features at 2.56 s vs the official values (train only)

Code: `hapt561.py` (extractor), `validate_561.py` (per-feature agreement), `model_check_561.py` (model check),
`test_561.py` (14 unit/consistency tests). Per-feature results: `agreement_2.56s.csv`. The test set was not used.
Independently re-checked; the two fixes from that check (MAD definition, gyro filter) are applied below.

## Agreement (held-out R^2 after fitting official = a * ours + b on train folds 0-2, scored on folds 3-4)
The official values are min-max scaled per feature (exactly [-1, 1]), which is affine, so this fit is the right
test. It would also forgive a wrong global scale or sign of a feature, which is harmless for modelling.

| Tag | R^2 | Features |
|---|---|---|
| match | >= 0.99 | 323 |
| good | 0.9-0.99 | 140 |
| weak | 0.5-0.9 | 82 |
| fail | < 0.5 | 16 |

The 16 fails, not claimed as faithful: entropy of tGravityAcc (3; the official one tracks gravity *mean*, so a
different definition) and tBodyGyro x/y (2); spectrum minimum of jerk signals (5); max-frequency index of jerk
magnitudes (2); the 22-25 Hz band of fBodyAccJerk (3; above the 20 Hz filter, mostly noise); one arCoeff of
tBodyAccJerkMag. `np.gradient` for jerk was tried: it fixes some and breaks more.

## Model check (same folds, same models, train CV, 5 folds)
| Model | Official 561 macro-F1 | Recreated 561 macro-F1 |
|---|---|---|
| LogReg | 0.847 | 0.845 (0.844 from the exported CSV, rounding) |
| SVM linear | 0.848 | 0.843 |
(For scale: the older 54-feature zero-phase set scores 0.801 under the same setup.)

Under the team's final settings and metric (LogReg C=0.1, balanced; macro recall; `fold` column; computed in
`slide_figures.py`, shown in `Why_Longer_Windows.ipynb` section 4): official 0.851, rebuilt 0.840; transition recall
0.771 vs 0.740 (lower in 3 of 5 folds). The rebuild costs a little, mostly on transitions, so window lengths are
compared only against our own rebuilt 2.56 s, never against the official file.

## Conventions (documented ones followed; open ones chosen by agreement on train)
- Causal filtering (lfilter); windows start 1 sample earlier than our anchor convention (shift -1).
- tBodyGyro = gyro minus its 2nd-order 0.10 Hz Butterworth low-pass. Not in features_info.txt. Gyro mean R^2
  0.34 -> about 1.0 (3-axis average). Checked that it is not overfit: fitting on folds 0-1 and scoring
  fold 2 (never touching 3-4) picks the same filter; the optimum is sharp (0.09 / 0.11 Hz give 0.99).
- MAD = mean absolute deviation (MATLAB mad() default), not median absolute deviation (Mad median R^2 0.93 -> 1.000).
- Spectrum = |FFT| / N over bins 1..N/2 (DC dropped). Dividing by N keeps a sinusoid's peak and band energies
  comparable across window lengths. Statistics over the spectrum (mean, energy, entropy, ...) still change scale with
  N for broadband signals (about 1/sqrt(N) or 1/N), so train and test within one window length; don't pool lengths.
- Frequency features in Hz: maxInds and meanFreq in Hz; the 14 bands are the Hz ranges of the 2.56 s bin bands
  ((lo - 0.5) w, (hi + 0.5) w], w = 50/128 Hz; bands starting at bin 1 also take every bin above 0 Hz.
  N = 64: all 14 bands populated (4 / 8 / 12 bins), 0.78 Hz resolution. N = 256: some bins sit exactly on an edge
  and go to the lower band (compared in units of w with a 1e-9 margin, deterministic).
- "Entropy" = mean of log(x^2) (MATLAB wentropy 'log energy' style), not Shannon entropy.
- Burg AR(4) (self-tested on a simulated AR(4)); correlation = Pearson x-y, x-z, y-z; angles in radians.
- Official tGravityAccMag (214-226) are exact copies of tBodyAccMag (201-213): a dataset bug, reproduced.
- Column order follows features.txt; its names are ambiguous (e.g. "tBodyAcc-ropy-1" three times for x/y/z,
  Skewness-1/Kurtosis-1 repeated per axis), so columns are identified by position. Checked by correlation
  against the official values: the per-axis interleaving and the band axis order by correlation against the official values.

## Caveats for the window-length experiment
- Conventions were picked looking at folds 3-4; re-selecting on folds 0-2 only gives the same choices.
- Causal whole-recording filters (0.3 Hz gravity, 0.1 Hz gyro high-pass) carry seconds of past-only context and
  a group delay, so even a 1.28 s window is not window-local and is slightly lagged vs the label. The effect is the
  same at every window length; state it when claiming "only the window varies".
- 69 train anchors are within 10 s of a recording start, where the filters' start-up transient is still decaying.
- This is our implementation of the documented recipe, not the authors' code. The window comparison uses the
  recreated set at every length (incl. 2.56 s); the official 561 is a reference point only.
