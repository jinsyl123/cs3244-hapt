"""Compare our 2.56 s 561 features with the official X_train values, feature by feature. Train only.

Official values are min-max scaled to [-1, 1] with unpublished constants, so for each feature we fit
official = a * ours + b on train folds 0-2 and score R^2 and residuals on held-out folds 3-4 (other subjects).
Run from temporal_windows/:  ~/cs3244-env/bin/python dataset_code/561/validate_561.py [key=value ...]   (overrides hapt561.CFG)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
sys.path.insert(0, str(ROOT / 'dataset_code/561'))
import hapt561 as H  # noqa: E402
from raw_windows import load  # noqa: E402
from window_features import PHASE1_VAL  # noqa: E402

HAPT = ROOT / 'smartphone+based+recognition+of+human+activities+and+postural+transitions'
OUT = ROOT / 'dataset_code/561'


def burg_selftest():
    rng = np.random.default_rng(0)
    true = np.array([-0.9, 0.5, -0.2, 0.1])                 # x[t] + a1 x[t-1] + ... = e[t]
    x = np.zeros(20000)
    e = rng.standard_normal(20000)
    for t in range(4, 20000):
        x[t] = -true @ x[t - 4:t][::-1] + e[t]
    est = H.burg(x[None])[0]
    assert np.allclose(est, true, atol=0.03), est
    return est


def build(shift=0, N=128):
    ds = load('train')
    recs = {}
    for (e, u) in ds.recs:
        acc = np.loadtxt(HAPT / f'RawData/acc_exp{e:02d}_user{u:02d}.txt')
        gyro = np.loadtxt(HAPT / f'RawData/gyro_exp{e:02d}_user{u:02d}.txt')
        recs[e, u] = H.signals(acc, gyro)
    return H.features_561(H.windows(recs, ds.anchors, N, shift)), ds.anchors


def agreement(ours, official, groups):
    fold = pd.Series(groups).map({s: k for k, v in enumerate(PHASE1_VAL) for s in v}).to_numpy()
    fit, ev = fold <= 2, fold >= 3
    rows = []
    for j in range(official.shape[1]):
        x, y = ours[:, j], official[:, j]
        if not np.isfinite(x).all() or x[fit].std() == 0:
            rows.append((np.nan, np.nan, np.nan)); continue
        a, b = np.polyfit(x[fit], y[fit], 1)
        r = y[ev] - (a * x[ev] + b)
        r2 = 1 - (r ** 2).sum() / ((y[ev] - y[ev].mean()) ** 2).sum()
        rows.append((r2, np.sqrt((r ** 2).mean()), np.corrcoef(x[ev], y[ev])[0, 1]))
    return pd.DataFrame(rows, columns=['R2_heldout', 'rmse_heldout', 'r_heldout'])


if __name__ == '__main__':
    shift = 0
    for kv in sys.argv[1:]:
        k, v = kv.split('=')
        if k == 'shift':
            shift = int(v)
        else:
            H.CFG[k] = type(H.CFG[k])(v) if not isinstance(H.CFG[k], bool) else v == 'True'
    t0 = time.time()
    print('Burg self-test (true -0.9 0.5 -0.2 0.1):', np.round(burg_selftest(), 3))
    names = [l.strip() for l in open(HAPT / 'features.txt') if l.strip()]
    official = np.loadtxt(HAPT / 'Train/X_train.txt')
    ours, anchors = build(shift)
    assert ours.shape == official.shape, (ours.shape, official.shape)
    rep = agreement(ours, official, anchors['user'].to_numpy())
    rep.insert(0, 'feature', names)
    rep.insert(0, 'no', np.arange(1, 562))
    rep['block'] = [n.split('-')[0] for n in names]
    rep['stat'] = [n.split('-')[1] for n in names]
    rep['tag'] = pd.cut(rep.R2_heldout, [-np.inf, 0.5, 0.9, 0.99, np.inf], labels=['fail', 'weak', 'good', 'match'])
    default = sys.argv[1:] == ['shift=-1']
    rep.to_csv(OUT / ('agreement_2.56s.csv' if default else 'agreement_2.56s_variant.csv'), index=False)
    print(f'\nCFG {H.CFG} shift={shift}  ({time.time() - t0:.0f} s)')
    print('\nTags (held-out R^2: match >= 0.99, good >= 0.9, weak >= 0.5, fail < 0.5):')
    print(rep.tag.value_counts().reindex(['match', 'good', 'weak', 'fail']).to_string())
    print('\nMedian held-out R^2 by stat:')
    print(rep.groupby('stat').R2_heldout.median().round(3).sort_values().to_string())
    print('\nMedian held-out R^2 by signal:')
    print(rep.groupby('block').R2_heldout.median().round(3).sort_values().to_string())
