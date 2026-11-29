"""Unit and consistency tests for hapt561.py. Run from temporal_windows/:  ~/cs3244-env/bin/python dataset_code/561/test_561.py"""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
sys.path.insert(0, str(ROOT / 'dataset_code/561'))
import hapt561 as H  # noqa: E402

results = []


def check(name, ok, detail=''):
    if not ok:
        raise AssertionError(f'FAIL  {name}  {detail}')
    results.append(name)
    print(f'PASS  {name}  {detail}')


def win_from(sig3, mag=None):
    """Window dict from one (n, N, 3) array used for every 3-axis signal (and its norm for magnitudes)."""
    m = np.linalg.norm(sig3, axis=2) if mag is None else mag
    w = {k: sig3 for k in ['tBodyAcc', 'tGravityAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']}
    w.update({k + 'Mag': m for k in ['tBodyAcc', 'tGravityAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']})
    return w


names = [l.strip() for l in open(ROOT / 'smartphone+based+recognition+of+human+activities+and+postural+transitions/features.txt') if l.strip()]
col = {}
for i, n in enumerate(names):
    col.setdefault(n, []).append(i)

# 1. Burg recovers a known AR(4)
rng = np.random.default_rng(0)
true = np.array([-0.9, 0.5, -0.2, 0.1])
x = np.zeros(20000)
e = rng.standard_normal(20000)
for t in range(4, 20000):
    x[t] = -true @ x[t - 4:t][::-1] + e[t]
est = H.burg(x[None])[0]
check('Burg recovers a simulated AR(4)', np.allclose(est, true, atol=0.03), str(np.round(est, 3)))

# 2. Known-frequency sine: peak frequency (maxInds) and band energy land in the right place, at every window length
for N in [64, 128, 256, 384]:
    t = np.arange(N) / H.FS
    f0 = 5.0
    s = np.sin(2 * np.pi * f0 * t)
    sig = np.stack([s, 0.5 * s, 0.2 * s], 1)[None]                    # (1, N, 3)
    out = H.features_561(win_from(sig))[0]
    mi = out[col['fBodyAcc-MaxInds-1'][0]]
    res = H.FS / N
    check(f'N={N}: 5 Hz sine -> maxInds within one bin of 5 Hz', abs(mi - f0) <= res + 1e-9, f'{mi:.3f} Hz (bin {res:.3f} Hz)')
    be = out[col['fBodyAcc-BandsEnergyOld-1'][0]:col['fBodyAcc-BandsEnergyOld-1'][0] + 8]   # x axis, bands 1-8 .. 57-64
    w = H.FS / 128
    band = int(np.floor(f0 / w + 0.5 - 1e-9) - 1) // 8                 # which 8-bin band holds 5 Hz
    check(f'N={N}: 5 Hz sine energy sits in the right 2.56 s band', int(np.argmax(be)) == band, f'band {np.argmax(be)} (expected {band})')

# 3. Constant signal: no NaN/inf anywhere (log of 0, zero variance, zero spectrum)
const = np.ones((2, 128, 3))
out = H.features_561(win_from(const))
check('constant signal -> 561 finite values', np.isfinite(out).all(), f'{(~np.isfinite(out)).sum()} non-finite')

# 4. Shape and order sanity
check('features.txt has 561 names', len(names) == 561)
check('angle (X, g) is 0 when gravity points along x', np.isclose(
    H.features_561(win_from(np.tile([1.0, 0, 0], (1, 128, 1))))[0][560 - 2], 0.0, atol=1e-6))

# 5. The 561 pipeline reads raw files itself, independent of the 54-feature (zero-phase) pipeline
src = inspect.getsource(H.signals)
check('hapt561.signals filters raw acc/gyro itself (no raw_windows import)', 'raw_windows' not in inspect.getsource(H)
      and 'medfilt' in src and '_filt' in src)

# 6. With the 54-feature pipeline's settings, our stats reproduce the exported 54-feature values
sys.path.insert(0, str(ROOT / 'dataset_code/561'))
import validate_561 as V  # noqa: E402
from window_features import get_window_features  # noqa: E402
saved = dict(H.CFG)
H.CFG.update(filter='zero', gyro_hp=0)
ours, anchors = V.build(shift=0)
H.CFG.clear(); H.CFG.update(saved)
X54 = get_window_features(2.56, 'train')[0]
pairs = {'mean': 'Mean', 'std': 'STD', 'max': 'Max', 'min': 'Min', 'energy': 'Energy', 'iqr': 'IQR'}
sigs = {'body': 'tBodyAcc', 'grav': 'tGravityAcc', 'gyro': 'tBodyGyro'}
worst = 0.0
for p, s in sigs.items():
    for st, ST in pairs.items():
        for a, ax in enumerate('xyz'):
            worst = max(worst, np.abs(ours[:, col[f'{s}-{ST}-{a + 1}'][0]] - X54[f'{p}_{ax}-{st}'].to_numpy()).max())
check('zero-phase + no gyro high-pass: our 54 overlapping stats = exported 54-feature table', worst < 1e-4, f'max diff {worst:.1e}')

print(f'\nALL {len(results)} CHECKS PASSED')
