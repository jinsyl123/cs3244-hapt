"""Temporal-context spec, traditional ML side: one summary-feature table per window length.

    from window_features import get_window_features, get_folds, scores
    X, y, groups = get_window_features(7.68, 'train')              # (7767, 54) DataFrame, default channels='9'
    X, y, groups = get_window_features(7.68, 'test', channels='raw6')
    folds = get_folds(groups)                                       # the 5 Phase 1 subject folds, checked by subject ID
    X, y, groups, meta = get_nn_windows(7.68, 'train', mode='dense')   # ConvGRU training: (23116, 9, 384)
    X, y, groups, meta = get_nn_windows(7.68, 'test')                  # ConvGRU scoring: (3162, 9, 384), official rows

Spec (checks: E_window_features/check_window_features.py):
- Rows: the official windows, same order as hapt_train.csv (train: 21 people, 7,767 rows) or X_test.txt
  (test: 9 people, 3,162 rows). load() raises if the rebuilt rows don't match y_<split> / subject_id_<split>.
- Window: W seconds centred on each official window centre, W in {1.28, 2.56, 5.12, 7.68, 8}
  (64 / 128 / 256 / 384 / 400 samples at 50 Hz). 2.56 s is the official window (to within 1 raw sample).
  8 s is the ConvGRU notebook's tuned window, an option next to the 128-sample grid. At 8 s one train official row
  runs past the end of its recording and is edge-padded (repeat the edge sample), exactly as Modelling_ConvGRU.ipynb
  does; no window up to 7.68 s needs padding (checked).
- Channels: '9' (default) = body acc xyz, gravity xyz, gyro xyz (tBodyAcc, tGravityAcc, tBodyGyro in features_info.txt).
  Alternatives for the channel sweep: 'raw6' = 20 Hz-filtered acc xyz + gyro xyz, '11' = '9' + |body acc|, |gyro|.
- Features: 6 per channel, from the dataset's own list (features_info.txt): mean, std, min, max,
  energy (mean of squares), IQR. 6 x 9 = 54 by default.
- Filtering is zero-phase on the whole recording (see raw_windows.py), so these are not the official features: at 2.56 s
  Pearson r vs the official features ranges 0.18-0.999 (15 of 54 below 0.9; lowest: body-acc mean, gyro mean).
  A causal filter reproduces the official accelerometer features (r about 1); official gyro has an extra, unknown step.
- The 0.3 Hz gravity filter reaches about +-2 s, so gravity/body channels carry context beyond short windows
  (a "1.28 s" window is not 1.28 s of information). 'raw6' is the least-smoothed set for a window-length check.
- No fitting happens here: scale inside each training fold (e.g. a StandardScaler in the pipeline).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from raw_windows import CHANNELS, DURATIONS, NAMES, STATS, features, load

CHANNEL_SETS = {'raw6': ('raw6', CHANNELS['raw6']),
                '9': ('eng11', CHANNELS['eng11'][:9]),
                '11': ('eng11', CHANNELS['eng11'])}
BASIC, TRANSITIONS = NAMES[:6], NAMES[6:]
WINDOWS = {**DURATIONS, 8.0: 400}   # seconds -> samples
PHASE1_VAL = [{6, 14, 19, 25}, {15, 16, 21, 22}, {3, 11, 27, 30}, {7, 8, 23, 26, 29}, {1, 5, 17, 28}]

_DS = {}


def _dataset(split):
    if split not in _DS:
        _DS[split] = load(split)
    return _DS[split]


def to_samples(W):
    """Window length in seconds (1.28 / 2.56 / 5.12 / 7.68 / 8) or samples (64 / 128 / 256 / 384 / 400) -> samples."""
    if W in WINDOWS:
        return WINDOWS[W]
    if W in WINDOWS.values():
        return int(W)
    raise ValueError(f'W={W} not allowed; use seconds {list(WINDOWS)} or samples {list(WINDOWS.values())}')


def _cut(ds, meta, n_w, rep, n_ch):
    """(n, n_w, n_ch) float32: rec[rep][c - n_w//2 : c - n_w//2 + n_w] for every (exp, user, centre) row of meta,
    edge-padded where a window runs past its recording (only 1 train row, at 8 s). Same slicing as the ConvGRU
    notebook's cut(). Returns the array and the number of padded windows."""
    X, h = np.empty((len(meta), n_w, n_ch), np.float32), n_w // 2
    n_pad = 0
    for (e, u), idx in meta.groupby(['exp', 'user'], sort=False).indices.items():
        sig = ds.recs[e, u][rep][:, :n_ch]
        c = meta['centre'].to_numpy()[idx]
        n_pad += int(((c - h < 0) | (c - h + n_w > len(sig))).sum())
        padded = np.pad(sig, ((h, h), (0, 0)), mode='edge')       # padded[i + h] = sig[i]
        X[idx] = padded[c[:, None] + np.arange(n_w)]               # window start c - h in sig = c in padded
    assert np.isfinite(X).all()
    return X, n_pad


def get_window_features(W, split='train', channels='9'):
    """X (n, 6 x channels) DataFrame with columns '<channel>-<stat>', y (activity names), groups (subject IDs)."""
    if split not in ('train', 'test'):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    if channels not in CHANNEL_SETS:
        raise ValueError(f'channels must be one of {list(CHANNEL_SETS)}, got {channels!r}')
    rep, names = CHANNEL_SETS[channels]
    ds = _dataset(split)
    n_w = to_samples(W)
    arr, n_pad = _cut(ds, ds.anchors, n_w, rep, len(names))          # '9' = first 9 of eng11
    assert n_pad == 0 or n_w == 400, f'{n_pad} windows padded at W={n_w}'
    X = pd.DataFrame(features(arr), columns=[f'{ch}-{st}' for st in STATS for ch in names])
    assert np.isfinite(X.values).all()
    y = pd.Series(ds.anchors['activity'].to_numpy(), name='activity')
    groups = pd.Series(ds.anchors['user'].to_numpy(), name='subject_id')
    return X, y, groups


def get_nn_windows(W=7.68, split='train', mode='anchors', channels='9', stride=25):
    """Raw time-series windows for the ConvGRU. X (n, channels, W samples) float32, y (activity names),
    groups (subject IDs), meta (exp, user, centre). A window is [centre - W/2, centre + W/2) of its recording
    (edge-padded only for the one train official row at 8 s).

    mode='anchors': one window per official row (train 7,767 / test 3,162), same rows and order as
        get_window_features, so scoring uses the same rows as everyone else.
    mode='dense' (train only): a window every `stride` samples (25 = 0.5 s) across each recording, labelled by its
        centre sample; windows centred on unlabelled samples are dropped. 23,116 windows at 7.68 s, 23,134 at 8 s.
        Transitions are over-represented vs the official rows (4-10x vs about 3x for basic activities): an official
        window must fit 2.56 s inside its segment, a dense one only needs its centre there, so short transitions
        (e.g. 21 of 44 SIT_TO_STAND segments) appear in dense training but never in scoring. Training only:
        train on dense windows of the training-fold subjects, score on anchor windows of the validation-fold
        subjects (get_folds on each array's groups gives the same subject split for fold k).
    """
    if mode not in ('anchors', 'dense'):
        raise ValueError(f"mode must be 'anchors' or 'dense', got {mode!r}")
    if mode == 'dense' and split != 'train':
        raise ValueError("mode='dense' is for training only; score on mode='anchors'")
    if split not in ('train', 'test'):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    if channels not in CHANNEL_SETS:
        raise ValueError(f'channels must be one of {list(CHANNEL_SETS)}, got {channels!r}')
    if not (isinstance(stride, (int, np.integer)) and stride > 0):
        raise ValueError(f'stride must be a positive int (samples), got {stride!r}')
    n_w = to_samples(W)
    rep, names = CHANNEL_SETS[channels]
    ds = _dataset(split)

    if mode == 'anchors':
        meta = ds.anchors[['exp', 'user', 'centre', 'activity']].copy()
    else:
        rows = []
        for (e, u), rec in ds.recs.items():
            c = np.arange(0, rec['n'] - n_w + 1, stride) + n_w // 2     # every window fully inside the recording
            c = c[rec['lab'][c] > 0]
            rows += [(e, u, int(ci), NAMES[rec['lab'][ci] - 1]) for ci in c]
        meta = pd.DataFrame(rows, columns=['exp', 'user', 'centre', 'activity'])

    X, n_pad = _cut(ds, meta, n_w, rep, len(names))
    assert n_pad == 0 or (n_w == 400 and mode == 'anchors'), f'{n_pad} windows padded at W={n_w}, mode={mode}'
    X = np.ascontiguousarray(X.transpose(0, 2, 1))
    y = pd.Series(meta.pop('activity').to_numpy(), name='activity')
    groups = pd.Series(meta['user'].to_numpy(), name='subject_id')
    meta.attrs['channels'] = list(names)
    return X, y, groups, meta.reset_index(drop=True)


def get_folds(groups):
    """The 5 subject folds used since Phase 1, as (train_idx, val_idx) pairs. Train split only.

    Built from the fixed subject lists, not GroupKFold: subjects 21 and 25 both have 434 rows, and GroupKFold breaks
    that tie differently across sklearn versions (1.9.1 gives the Phase 1 folds, 1.6.1 swaps 21 and 25).
    """
    g = np.asarray(groups)
    assert set(g) == set().union(*PHASE1_VAL), 'groups are not the 21 train subjects'
    return [(np.flatnonzero(~np.isin(g, list(val))), np.flatnonzero(np.isin(g, list(val)))) for val in PHASE1_VAL]


def _as_names(y):
    """Activity names; integer ids 1-12 are mapped to names. Anything else raises (instead of silently scoring 0)."""
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):
        if not ((y >= 1) & (y <= 12)).all():
            raise ValueError('integer labels must be activity ids 1-12 (not 0-11)')
        return np.array(NAMES, dtype=object)[y - 1]
    bad = set(y) - set(NAMES)
    if bad:
        raise ValueError(f'unknown labels {sorted(map(str, bad))[:5]}; use activity names or ids 1-12')
    return y


def scores(y_true, y_pred):
    """The shared metrics. Labels: activity names or ids 1-12. Macro averages over the classes present in y_true or
    y_pred (sklearn default; all 12 are present in every fold and in test), basic / transition over their fixed 6."""
    y_true, y_pred = _as_names(y_true), _as_names(y_pred)
    return {'macro-F1': f1_score(y_true, y_pred, average='macro'),
            'macro-recall': recall_score(y_true, y_pred, average='macro'),
            'basic macro-F1': f1_score(y_true, y_pred, labels=BASIC, average='macro'),
            'transition macro-F1': f1_score(y_true, y_pred, labels=TRANSITIONS, average='macro')}
