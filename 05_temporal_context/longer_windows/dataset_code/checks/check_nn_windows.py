"""Data checks for get_nn_windows (no models). Run from temporal_windows/:  python dataset_code/checks/check_nn_windows.py

The dense-window labels and values are rebuilt independently of raw_windows.py: raw files and labels.txt re-read,
filtering redone by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
from raw_windows import features, NAMES  # noqa: E402
from window_features import get_folds, get_nn_windows, get_window_features  # noqa: E402

HAPT = ROOT / 'smartphone+based+recognition+of+human+activities+and+postural+transitions'
results = []


def check(name, ok, detail=''):
    if not ok:
        raise AssertionError(f'FAIL  {name}  {detail}')
    results.append(name)
    print(f'PASS  {name}  {detail}')


def rejects(**kw):
    try:
        get_nn_windows(**kw)
    except ValueError:
        return True
    return False


# ---- 1. Anchor mode = the official rows, consistent with get_window_features ----
for split, n in [('train', 7767), ('test', 3162)]:
    for s, w in [(2.56, 128), (7.68, 384)]:
        X, y, g, meta = get_nn_windows(s, split)
        Xf, yf, gf = get_window_features(s, split)
        check(f'{split} anchors {s} s: shape (n, 9, W), float32, finite',
              X.shape == (n, 9, w) and X.dtype == np.float32 and np.isfinite(X).all(), str(X.shape))
        check(f'{split} anchors {s} s: same y and subjects as get_window_features, row by row',
              y.equals(yf) and g.equals(gf))
        # the 54 summary features of the NN windows must equal the traditional-ML table: same signal, same rows
        diff = np.abs(features(X.transpose(0, 2, 1)) - Xf.to_numpy()).max()
        check(f'{split} anchors {s} s: summary stats of NN windows = get_window_features table', diff < 1e-5,
              f'max abs diff {diff:.1e}')
check('channel order = body xyz, gravity xyz, gyro xyz', meta.attrs['channels'] ==
      ['body_x', 'body_y', 'body_z', 'grav_x', 'grav_y', 'grav_z', 'gyro_x', 'gyro_y', 'gyro_z'])

# ---- 2. Dense mode, rebuilt independently ----
Xd, yd, gd, md = get_nn_windows(7.68, 'train', mode='dense')
check('dense 7.68 s: shape, float32, finite', Xd.shape == (23116, 9, 384) and Xd.dtype == np.float32
      and np.isfinite(Xd).all(), f'{Xd.shape}, {Xd.nbytes / 1e6:.0f} MB')

lab = pd.read_csv(HAPT / 'RawData/labels.txt', sep=r'\s+', header=None, names=['exp', 'user', 'act', 'start', 'end'])
train_users = set(get_window_features(2.56)[2])
lab = lab[lab.user.isin(train_users)]
b20, a20 = butter(3, 20, fs=50)
b03, a03 = butter(3, 0.3, fs=50)
expected, sig = [], {}
for (e, u), segs in lab.groupby(['exp', 'user'], sort=False):
    acc = np.loadtxt(HAPT / f'RawData/acc_exp{e:02d}_user{u:02d}.txt')
    gyr = np.loadtxt(HAPT / f'RawData/gyro_exp{e:02d}_user{u:02d}.txt')
    per_sample = np.zeros(len(acc), int)
    for r in segs.itertuples():
        per_sample[r.start - 1:r.end] = r.act        # labels.txt: 1-based, inclusive
    for c in range(192, len(acc) - 192 + 1, 25):
        if per_sample[c]:
            expected.append((e, u, c, NAMES[per_sample[c] - 1]))
    acc = filtfilt(b20, a20, medfilt(acc, (3, 1)), axis=0)
    gyr = filtfilt(b20, a20, medfilt(gyr, (3, 1)), axis=0)
    grav = filtfilt(b03, a03, acc, axis=0)
    sig[e, u] = np.c_[acc - grav, grav, gyr]
expected = pd.DataFrame(expected, columns=['exp', 'user', 'centre', 'activity'])
check('dense: windows, centres and labels match an independent rebuild from labels.txt',
      len(expected) == len(md) and np.array_equal(expected[['exp', 'user', 'centre']], md[['exp', 'user', 'centre']])
      and np.array_equal(expected.activity, yd), f'{len(expected)} windows')
rows = np.random.default_rng(0).choice(len(md), 300, replace=False)
worst = max(np.abs(sig[e, u][c - 192:c + 192].T - Xd[i]).max()
            for i, (e, u, c) in zip(rows, md.iloc[rows][['exp', 'user', 'centre']].itertuples(index=False)))
check('dense: 300 random windows equal the hand-filtered raw signal', worst < 1e-4, f'max abs diff {worst:.1e}')

steps = md.groupby(['exp', 'user']).centre.diff().dropna()
check('dense: centres sit on a 0.5 s (25-sample) grid within each recording', (steps % 25 == 0).all() and steps.min() == 25)
check('dense: only train subjects, all 21 of them', set(gd) == train_users and len(set(gd)) == 21)
counts = yd.value_counts().reindex(NAMES)
check('dense: all 12 classes present', counts.notna().all() and (counts > 0).all(),
      ' '.join(f'{k}:{v}' for k, v in counts.items()))
anchor_counts = get_window_features(2.56)[1].value_counts().reindex(NAMES)
ratio = counts / anchor_counts
# Basic activities: about 64/25 = 2.6x plus segment edges. Transitions: higher, because a dense window only needs its
# centre in the segment, while an official window must fit 2.56 s inside it (21 of 44 SIT_TO_STAND segments are shorter
# than that and have no official row at all).
check('dense: basic classes about 3x the anchors (stride 25 vs 64)', ratio[NAMES[:6]].between(2.5, 3.5).all(),
      f'{ratio[NAMES[:6]].min():.2f}-{ratio[NAMES[:6]].max():.2f}')
check('dense: transitions over-represented vs anchors (centre-only labelling)', (ratio[NAMES[6:]] > 3.5).all(),
      ' '.join(f'{k}:{v:.1f}x' for k, v in ratio[NAMES[6:]].items()))

# Where a dense centre coincides with an official centre, the window and label must be identical
Xa, ya, ga, ma = get_nn_windows(7.68, 'train')
key_a = {(e, u, c): i for i, (e, u, c) in enumerate(ma[['exp', 'user', 'centre']].itertuples(index=False))}
shared = [(i, key_a[k]) for i, k in enumerate(md[['exp', 'user', 'centre']].itertuples(index=False, name=None)) if k in key_a]
check('dense vs anchors: identical window and label where centres coincide',
      len(shared) > 0 and all(np.array_equal(Xd[i], Xa[j]) and yd[i] == ya[j] for i, j in shared),
      f'{len(shared)} shared centres')

# ---- 3. Folds: dense training + anchor scoring use the same subject split ----
fd, fa = get_folds(gd), get_folds(ga)
ok = all(set(gd[trd]) == set(ga[tra]) and set(gd[vad]) == set(ga[vaa]) and not set(gd[trd]) & set(ga[vaa])
         for (trd, vad), (tra, vaa) in zip(fd, fa))
check('folds: fold k has the same subjects in dense and anchors; dense training never sees validation subjects', ok)

# ---- 4. Guards ----
check("mode='dense' on test rejected", rejects(split='test', mode='dense'))
X8, y8, g8, m8 = get_nn_windows(8, 'train', mode='dense')
check('dense 8 s: 23,134 windows, no padding needed', X8.shape == (23134, 9, 400), str(X8.shape))
check('W = 8.5 s, bad mode, bad channels, bad stride rejected',
      all([rejects(W=8.5), rejects(mode='slide'), rejects(channels='12'), rejects(mode='dense', stride=0),
           rejects(mode='dense', stride=12.5)]))
X6 = get_nn_windows(7.68, 'test', channels='raw6')[0]
X11 = get_nn_windows(7.68, 'test', channels='11')[0]
check("channel sets: raw6 (n, 6, W), 11 (n, 11, W) and its first 9 = '9'",
      X6.shape[1] == 6 and X11.shape[1] == 11 and np.array_equal(X11[:, :9], get_nn_windows(7.68, 'test')[0]))
check('second call identical', np.array_equal(get_nn_windows(7.68, 'train', mode='dense')[0], Xd))

print(f'\nALL {len(results)} CHECKS PASSED')
