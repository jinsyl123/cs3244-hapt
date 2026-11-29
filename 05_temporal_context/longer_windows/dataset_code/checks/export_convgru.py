"""ConvGRU raw-window files at 1.28 / 2.56 / 5.12 / 7.68 s (same windows as traditional_ml_561), reloaded and verified.

Run from temporal_windows/:  ~/cs3244-env/bin/python dataset_code/checks/export_convgru.py
Output: datasets/convgru/nn_{W}s_{train_dense,train_anchors,test_anchors}.npz
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
from window_features import PHASE1_VAL, get_nn_windows  # noqa: E402

OUT = ROOT / 'datasets/convgru'
OUT.mkdir(parents=True, exist_ok=True)
FOLD_OF = {s: k for k, v in enumerate(PHASE1_VAL) for s in v}
HAPT = ROOT / 'smartphone+based+recognition+of+human+activities+and+postural+transitions'

files = {}
for s in [1.28, 2.56, 5.12, 7.68]:
    for split, mode, tag in [('train', 'dense', 'train_dense'), ('train', 'anchors', 'train_anchors'),
                             ('test', 'anchors', 'test_anchors')]:
        X, y, g, meta = get_nn_windows(s, split, mode=mode)
        fold = g.map(FOLD_OF).to_numpy() if split == 'train' else np.full(len(g), -1)
        p = OUT / f'nn_{s}s_{tag}.npz'
        np.savez_compressed(p, X=X, y=y.to_numpy().astype(str), subject_id=g.to_numpy(), fold=fold,
                            exp=meta.exp.to_numpy(), centre=meta.centre.to_numpy(), channels=np.array(meta.attrs['channels']))
        files[p] = (s, split, mode)
        print(f'wrote {p.name}: X {X.shape}, {p.stat().st_size / 1e6:.1f} MB')

print()
y_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/y_{sp}.txt', dtype=int) for sp in ['train', 'test']}
s_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/subject_id_{sp}.txt', dtype=int) for sp in ['train', 'test']}
from raw_windows import NAMES  # noqa: E402
for p, (s, split, mode) in files.items():
    d = np.load(p)                                   # no pickle needed
    X, y, g, meta = get_nn_windows(s, split, mode=mode)
    assert np.array_equal(d['X'], X) and np.array_equal(d['y'], y.to_numpy().astype(str)) and np.isfinite(d['X']).all()
    if mode == 'anchors':
        assert np.array_equal(d['y'], np.array(NAMES)[y_off[split] - 1]) and np.array_equal(d['subject_id'], s_off[split])
    if split == 'train':
        assert [set(d['subject_id'][d['fold'] == k]) for k in range(5)] == PHASE1_VAL
    else:
        assert (d['fold'] == -1).all()
    print(f'OK  {p.name}: {len(d["y"])} rows, X {d["X"].shape}, labels/subjects/folds right')
print('\nALL CONVGRU FILES WRITTEN, RELOADED AND VERIFIED')
