"""ConvGRU raw windows built from the SAME signals as traditional_ml_561 (causal filtering + 0.1 Hz gyro high-pass,
hapt561.signals), cut at the same windows (shift -1), with all 20 signals the 561 features are computed from.
The model owner picks the channels.

Run from temporal_windows/ or from this folder:  ~/cs3244-env/bin/python dataset_code/export_convgru_causal.py
Output: data/rebuilt_windows/convgru_causal/nn_{W}s_{train_dense,train_anchors,test_anchors}.npz
  X (n, 20, W) float32, y, subject_id, fold, exp, centre, channels  (same keys as convgru/)
  channels 0-8 = body acc xyz, gravity xyz, gyro xyz: the same 9 signals as convgru/, so X[:, :9] is a drop-in.

Verified: rows/labels/subjects = official; folds right; anchor and dense centres = convgru/; recomputing the 561
features from the anchor windows reproduces traditional_ml_561/ (same signals, same windows).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / '561')]
import hapt561 as H  # noqa: E402
from raw_windows import NAMES, load  # noqa: E402
from paths import HAPT, REBUILT  # noqa: E402
from window_features import PHASE1_VAL  # noqa: E402

DATA = REBUILT
OUT = DATA / 'convgru_causal'
SHIFT = -1                                    # as traditional_ml_561 (manifest.json window_shift_samples)
WINDOWS = {1.28: 64, 2.56: 128, 5.12: 256, 7.68: 384}
STRIDE = 25                                   # dense: a window every 0.5 s, as convgru/
FOLD_OF = {s: k for k, v in enumerate(PHASE1_VAL) for s in v}
SIG3 = ['tBodyAcc', 'tGravityAcc', 'tBodyGyro', 'tBodyAccJerk', 'tBodyGyroJerk']
MAGS = [k + 'Mag' for k in SIG3]
CHANNELS = [f'{k}_{a}' for k in SIG3 for a in 'xyz'] + MAGS     # 20


def stack(sig):
    """dict of whole-recording signals -> (T, 20) float64 in CHANNELS order."""
    return np.column_stack([sig[k] for k in SIG3] + [sig[k][:, None] for k in MAGS])


def cut(recs, meta, N):
    """(n, 20, N) float64, window [c + SHIFT - N/2, c + SHIFT + N/2) of each row's recording. No padding allowed."""
    X = np.empty((len(meta), len(CHANNELS), N))
    for (e, u), idx in meta.groupby(['exp', 'user'], sort=False).indices.items():
        s = meta['centre'].to_numpy()[idx] + SHIFT - N // 2
        sig = recs[e, u]
        assert (s >= 0).all() and (s + N <= len(sig)).all(), (e, u, N)
        X[idx] = sig[s[:, None] + np.arange(N)].transpose(0, 2, 1)
    return X


def dense_meta(ds, N):
    """Same centres and labels as convgru/ dense windows; drops any window that would start before the recording
    after the -1 shift (it would need padding)."""
    rows = []
    for (e, u), rec in ds.recs.items():
        c = np.arange(0, rec['n'] - N + 1, STRIDE) + N // 2
        c = c[(rec['lab'][c] > 0) & (c + SHIFT - N // 2 >= 0)]
        rows += [(e, u, int(ci), NAMES[rec['lab'][ci] - 1]) for ci in c]
    return pd.DataFrame(rows, columns=['exp', 'user', 'centre', 'activity'])


def save(path, X, meta, split):
    fold = meta.user.map(FOLD_OF).to_numpy() if split == 'train' else np.full(len(meta), -1)
    np.savez_compressed(path, X=X.astype(np.float32), y=meta.activity.to_numpy().astype(str), subject_id=meta.user.to_numpy(), fold=fold,
                        exp=meta.exp.to_numpy(), centre=meta.centre.to_numpy(), channels=np.array(CHANNELS))


def features_from(X):
    """(n, 20, N) windows -> (n, 561) with hapt561.features_561."""
    win = {k: X[:, 3 * i:3 * i + 3].transpose(0, 2, 1) for i, k in enumerate(SIG3)}
    win.update({k: X[:, 15 + i] for i, k in enumerate(MAGS)})
    return H.features_561(win)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/y_{sp}.txt', dtype=int) for sp in ['train', 'test']}
    s_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/subject_id_{sp}.txt', dtype=int) for sp in ['train', 'test']}
    for split in ['train', 'test']:
        ds = load(split, HAPT)
        sigs = {k: H.signals(np.loadtxt(HAPT / f'RawData/acc_exp{k[0]:02d}_user{k[1]:02d}.txt'),
                             np.loadtxt(HAPT / f'RawData/gyro_exp{k[0]:02d}_user{k[1]:02d}.txt')) for k in ds.recs}
        recs = {k: stack(v) for k, v in sigs.items()}
        anchors = ds.anchors[['exp', 'user', 'centre', 'activity']]
        for s, N in WINDOWS.items():
            jobs = [('anchors', anchors)] + ([('dense', dense_meta(ds, N))] if split == 'train' else [])
            for mode, meta in jobs:
                X = cut(recs, meta, N)
                assert np.isfinite(X).all()
                p = OUT / f'nn_{s}s_{split}_{mode}.npz'
                save(p, X, meta, split)
                d = np.load(p)
                # 1. labels, subjects, folds
                if mode == 'anchors':
                    assert np.array_equal(d['y'], np.array(NAMES)[y_off[split] - 1])
                    assert np.array_equal(d['subject_id'], s_off[split])
                if split == 'train':
                    assert [set(d['subject_id'][d['fold'] == k]) for k in range(5)] == PHASE1_VAL
                else:
                    assert (d['fold'] == -1).all()
                # 2. same rows/centres as the existing convgru/ files
                old = np.load(DATA / f'convgru/nn_{s}s_{split}_{mode}.npz')
                if mode == 'anchors':
                    assert np.array_equal(d['centre'], old['centre']) and np.array_equal(d['exp'], old['exp'])
                    assert np.array_equal(d['y'], old['y'])
                    same = 'same rows as convgru/'
                else:
                    o = pd.DataFrame({'exp': old['exp'], 'centre': old['centre'], 'y': old['y']})
                    n = pd.DataFrame({'exp': d['exp'], 'centre': d['centre'], 'y': d['y']})
                    m = o.merge(n, on=['exp', 'centre'], how='left', suffixes=('', '_new'))
                    assert (m.y_new.isna() | (m.y == m.y_new)).all() and m.y_new.notna().sum() == len(n)
                    same = f'{len(n)} of convgru/\'s {len(o)} windows (dropped {len(o) - len(n)} needing padding)'
                # 3. anchors: the 561 features recomputed from these windows = traditional_ml_561 (exactly, in float64;
                #    float32 storage then perturbs a few ill-conditioned features, e.g. arCoeff of the near-constant gravity)
                if mode == 'anchors':
                    ref = pd.read_csv(DATA / f'traditional_ml_561/features561_{s}s_{split}.csv').iloc[:, 11:].to_numpy()
                    F64 = features_from(X)
                    assert np.allclose(F64, ref, rtol=1e-8, atol=1e-10), (s, split)
                    F32 = features_from(d['X'].astype(np.float64))
                    r = np.array([np.corrcoef(F32[:, j], ref[:, j])[0, 1] for j in range(561)])
                    same += f'; 561 from X = traditional_ml_561 exactly (float64); after float32 storage {(r < 0.999).sum()} features r < 0.999'
                print(f'OK  {p.name}: X {d["X"].shape}, {p.stat().st_size / 1e6:.0f} MB, labels/subjects/folds right, {same}')
    print('\nALL CONVGRU_CAUSAL FILES WRITTEN, RELOADED AND VERIFIED')


if __name__ == '__main__':
    main()
