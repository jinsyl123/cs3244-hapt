"""Phase 2 raw windows: centred windows on the official HAPT window centres (anchors).

Shared by the Q4 notebook (Raw_Windows.ipynb) and whoever builds the NN.

    from raw_windows import load, window_array, features, coverage, nn_inputs
    ds = load('train')                       # checks the anchors match y_train / subject_id_train row by row
    X = window_array(ds, 384, 'raw6')        # (7767, 384, 6) float32, same row order as hapt_train.csv
    X, y, groups, meta = nn_inputs(384, 'eng11')   # NN hand-off, standalone

Conventions:
- labels.txt start/end are inclusive; 1-based is an assumption -> python slice [start-1, end). Checked: consistent
  with the official gravity features to within 1 raw sample, not proven.
- Zero-phase filtering is deliberate (time-aligned with the labels); the official features look causal, so this is not a
  reproduction of the official feature pipeline.
- Anchors: 128-sample windows, stride 64, fully inside each labelled segment, in labels.txt order.
  The anchor centre c is the first sample of the window's second half; a window of W samples is [c - W/2, c + W/2).
- Label of every window = the anchor's (official) label, whatever W is. Unlabelled samples stay in as signal.
- Preprocessing runs on the WHOLE recording before cutting: median filter (k=3) -> 3rd-order 20 Hz Butterworth
  -> 3rd-order 0.3 Hz Butterworth for gravity, all zero-phase (filtfilt). The 0.3 Hz filter reaches about ±2.1 s
  (90% of its impulse response), so gravity/body channels carry context from outside short windows; the 20 Hz
  filter reaches about ±0.26 s (99%, an empirical estimate). Raw-6 is therefore less temporally smoothed, not
  window-local, and is the input used for the window-duration comparison (Q4).
- Raw-6 = 20 Hz-filtered acc xyz (g) + gyro xyz (rad/s).
  Eng-11 = body acc xyz, gravity xyz, gyro xyz, |body acc|, |gyro|  (assumed definition, confirm with the NN owner).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt

FS = 50
DURATIONS = {1.28: 64, 2.56: 128, 5.12: 256, 7.68: 384}   # seconds -> samples
MAX_W = 384                                                # common validity mask: every duration uses the same anchors
HAPT_DIR = 'smartphone+based+recognition+of+human+activities+and+postural+transitions'
NAMES = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING',
         'STAND_TO_SIT', 'SIT_TO_STAND', 'SIT_TO_LIE', 'LIE_TO_SIT', 'STAND_TO_LIE', 'LIE_TO_STAND']
CHANNELS = {'raw6': ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z'],
            'eng11': ['body_x', 'body_y', 'body_z', 'grav_x', 'grav_y', 'grav_z', 'gyro_x', 'gyro_y', 'gyro_z',
                      'body_mag', 'gyro_mag']}
STATS = ['mean', 'std', 'min', 'max', 'energy', 'iqr']

_B20, _A20 = butter(3, 20, fs=FS)
_B03, _A03 = butter(3, 0.3, fs=FS)


def find_hapt(start=None):
    """The repo's data/raw/hapt/ (see paths.py); otherwise a HAPT folder next to this file, the working directory, or a parent."""
    from paths import HAPT
    if (HAPT / 'RawData').exists():
        return HAPT
    for base in [Path(start or Path.cwd()), Path(__file__).resolve().parent]:
        for p in [base, *base.parents]:
            if (p / HAPT_DIR / 'RawData').exists():
                return p / HAPT_DIR
    raise FileNotFoundError(f'{HAPT_DIR}/RawData not found above {start or Path.cwd()}')


def preprocess(acc, gyro):
    """Whole-recording filtering. Returns (raw6, eng11), each (n_samples, channels)."""
    acc_f = filtfilt(_B20, _A20, medfilt(acc, (3, 1)), axis=0)
    gyr_f = filtfilt(_B20, _A20, medfilt(gyro, (3, 1)), axis=0)
    grav = filtfilt(_B03, _A03, acc_f, axis=0)
    body = acc_f - grav
    raw6 = np.column_stack([acc_f, gyr_f])
    eng11 = np.column_stack([body, grav, gyr_f, np.linalg.norm(body, axis=1), np.linalg.norm(gyr_f, axis=1)])
    return raw6.astype(np.float32), eng11.astype(np.float32)


@dataclass
class Dataset:
    anchors: pd.DataFrame   # one row per official window: exp, user, act, activity, seg, centre, seg_dur
    recs: dict              # (exp, user) -> dict(raw6, eng11, lab, sid, n)


def load(split='train', root=None):
    """Rebuild the official anchors for `split` from the raw recordings and check them against the official files."""
    hapt = Path(root) if root else find_hapt()
    split_dir = 'Train' if split == 'train' else 'Test'
    y_off = np.loadtxt(hapt / f'{split_dir}/y_{split}.txt', dtype=int)
    s_off = np.loadtxt(hapt / f'{split_dir}/subject_id_{split}.txt', dtype=int)
    labels = pd.read_csv(hapt / 'RawData/labels.txt', sep=r'\s+', header=None, names=['exp', 'user', 'act', 'start', 'end'])
    labels = labels[labels.user.isin(np.unique(s_off))].reset_index(drop=True)

    recs = {}
    for (e, u), segs in labels.groupby(['exp', 'user'], sort=False):
        acc = np.loadtxt(hapt / f'RawData/acc_exp{e:02d}_user{u:02d}.txt')
        gyro = np.loadtxt(hapt / f'RawData/gyro_exp{e:02d}_user{u:02d}.txt')
        assert len(acc) == len(gyro), (e, u)
        n = len(acc)
        lab, sid = np.zeros(n, int), -np.ones(n, int)    # per-sample label (0 = unlabelled) and segment id
        for i, r in segs.iterrows():
            lab[r.start - 1:r.end], sid[r.start - 1:r.end] = r.act, i
        raw6, eng11 = preprocess(acc, gyro)
        recs[e, u] = dict(raw6=raw6, eng11=eng11, lab=lab, sid=sid, n=n)

    rows = []
    for r in labels.itertuples():
        n_seg = r.end - r.start + 1
        for k in range(max(0, (n_seg - 128) // 64 + 1)):
            rows.append((r.exp, r.user, r.act, r.Index, r.start - 1 + 64 * k + 64, n_seg / FS))
    anchors = pd.DataFrame(rows, columns=['exp', 'user', 'act', 'seg', 'centre', 'seg_dur'])
    anchors['activity'] = anchors['act'].map(dict(enumerate(NAMES, start=1)))

    if not (len(anchors) == len(y_off) and np.array_equal(anchors.act, y_off) and np.array_equal(anchors.user, s_off)):
        raise AssertionError(f'{split}: rebuilt anchors do not match y_{split}/subject_id_{split} row by row')
    n_rec = anchors.apply(lambda r: recs[r.exp, r.user]['n'], axis=1)
    valid = (anchors.centre - MAX_W // 2 >= 0) & (anchors.centre + MAX_W // 2 <= n_rec)
    if not valid.all():   # never happens on the train set (0 exclusions); fail loudly rather than silently drop rows
        raise AssertionError(f'{(~valid).sum()} anchors do not fit a {MAX_W}-sample window')
    return Dataset(anchors=anchors, recs=recs)


def window_array(ds, W, rep='raw6', offset=0):
    """(n_anchors, W, channels) float32 of the window [c + offset - W/2, c + offset + W/2) around every anchor."""
    out = np.empty((len(ds.anchors), W, len(CHANNELS[rep])), np.float32)
    for i, (e, u, c) in enumerate(ds.anchors[['exp', 'user', 'centre']].itertuples(index=False)):
        s = c + offset - W // 2
        rec = ds.recs[e, u]
        # a negative start would silently wrap around in numpy
        assert 0 <= s and s + W <= rec['n'], f'window [{s}, {s + W}) outside exp{e} user{u} (n={rec["n"]})'
        out[i] = rec[rep][s:s + W]
    return out


def features(arr):
    """Per-channel mean, std, min, max, energy (mean of squares), IQR of (n, T, C) windows -> (n, 6C) array,
    columns in the order of feature_names()."""
    q75, q25 = np.percentile(arr, [75, 25], axis=1)
    return np.concatenate([arr.mean(1), arr.std(1), arr.min(1), arr.max(1), (arr ** 2).mean(1), q75 - q25], axis=1)


def feature_names(rep, prefix=''):
    return [f'{prefix}{ch}-{st}' for st in STATS for ch in CHANNELS[rep]]


def coverage(ds, W):
    """Fraction of each W-sample window that is: the anchor's own segment, the same class in another segment,
    a different activity, or unlabelled (these four sum to 1)."""
    rows = []
    for r in ds.anchors.itertuples():
        rec = ds.recs[r.exp, r.user]
        sl = slice(r.centre - W // 2, r.centre + W // 2)
        lab, sid = rec['lab'][sl], rec['sid'][sl]
        rows.append(((sid == r.seg).mean(), ((lab == r.act) & (sid != r.seg)).mean(),
                     ((lab != r.act) & (lab > 0)).mean(), (lab == 0).mean()))
    cov = pd.DataFrame(rows, columns=['own', 'same_other', 'different', 'unlabelled'], index=ds.anchors.index)
    assert np.allclose(cov.sum(axis=1), 1)
    return cov


_CACHE = {}


def nn_inputs(W, rep='raw6', split='train'):
    """NN hand-off. X (n, W, C) float32, y (n,) activity ids 1-12, groups (n,) subject ids, meta DataFrame.

    Rows are in the official order (same as hapt_train.csv), identical for every W and rep.
    meta: anchor_id, exp, user, act, activity, centre (0-based sample index of the window's second half),
    seg_dur (s), W, plus meta.attrs['channels'] with the channel names in X's last axis.
    Scale X inside each training fold (e.g. per-channel mean/std from the training subjects only).
    """
    assert W in DURATIONS.values(), f'W must be one of {sorted(DURATIONS.values())}'
    if split not in _CACHE:
        _CACHE[split] = load(split)
    ds = _CACHE[split]
    meta = ds.anchors[['exp', 'user', 'act', 'activity', 'centre', 'seg_dur']].copy()
    meta.insert(0, 'anchor_id', np.arange(len(meta)))
    meta['W'] = W
    meta.attrs['channels'] = CHANNELS[rep]
    return window_array(ds, W, rep), meta['act'].to_numpy(), meta['user'].to_numpy(), meta
