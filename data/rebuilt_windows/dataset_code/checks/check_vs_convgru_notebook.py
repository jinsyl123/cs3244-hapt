"""get_nn_windows vs the ConvGRU notebook's own windowing code, run verbatim. Must be bit-identical.

Run from the repo root (any folder works):  python data/rebuilt_windows/dataset_code/checks/check_vs_convgru_notebook.py [path/to/Modelling_ConvGRU.ipynb]
(pass the path to Modelling_ConvGRU.ipynb)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401  (used by the notebook code)
from scipy.signal import butter, filtfilt, medfilt  # noqa: F401  (used by the notebook code)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
from window_features import NAMES as OUR_NAMES, get_nn_windows  # noqa: E402

if len(sys.argv) < 2:
    sys.exit('usage: python data/rebuilt_windows/dataset_code/checks/check_vs_convgru_notebook.py path/to/Modelling_ConvGRU.ipynb')
NB = Path(sys.argv[1])

# ---- the notebook's constants and code cells (Step 1a, 1b, 2), executed as written; display() is a no-op ----
from paths import HAPT as RAW  # noqa: E402
FS, STEP = 50, 25
TRAIN_SUBJECTS = [1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]
TEST_SUBJECTS = [2, 4, 9, 10, 12, 13, 18, 20, 24]
CLASSES, BASIC, TRANS = np.arange(1, 13), np.arange(1, 7), np.arange(7, 13)
NAMES = dict(enumerate(OUR_NAMES, start=1))   # the notebook's NAMES: activity id -> name
display = lambda *a, **k: None  # noqa: E731
for cell in json.load(open(NB))['cells']:
    src = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and any(k in src for k in ['Step 1a', 'Step 1b', 'Step 2:']):
        exec(src)

fails = 0
for W, s in [(64, 1.28), (128, 2.56), (256, 5.12), (384, 7.68)]:
    Xr, yr, mr = make_windows(TRAIN_SUBJECTS, W)  # noqa: F821  (defined by the notebook)
    Xo, yo, _, mo = get_nn_windows(s, 'train', mode='dense')
    a, b = np.lexsort((mr.centre, mr.exp)), np.lexsort((mo.centre, mo.exp))
    ok = (len(Xr) == len(Xo) and np.array_equal(mr.exp.values[a], mo.exp.values[b])
          and np.array_equal(mr.centre.values[a], mo.centre.values[b])
          and np.array_equal([OUR_NAMES[v - 1] for v in yr[a]], yo.values[b]) and np.array_equal(Xr[a], Xo[b]))
    fails += not ok
    print(f'{"PASS" if ok else "FAIL"}  W={W} dense: notebook {len(Xr)} vs ours {len(Xo)}, windows/labels/values identical')
    for split in ['train', 'test']:
        rows = ROWS[split]  # noqa: F821
        Xr = cut_rows(rows, W)  # noqa: F821
        Xo, yo, _, mo = get_nn_windows(s, split)
        ok = (np.array_equal(rows[['exp', 'centre']].values, mo[['exp', 'centre']].values)
              and np.array_equal([OUR_NAMES[v - 1] for v in rows.y_true], yo) and np.array_equal(Xr, Xo))
        fails += not ok
        print(f'{"PASS" if ok else "FAIL"}  W={W} {split} official rows: {len(Xr)} rows, order/labels/values identical'
              f'{" (incl. the edge-padded row)" if W == 400 and split == "train" else ""}')
assert fails == 0, f'{fails} comparisons failed'
print('\nALL IDENTICAL TO THE CONVGRU NOTEBOOK')
