"""Recreated 561 features at 1.28 / 2.56 / 5.12 / 7.68 s for train and test, exported and re-verified.

Run from temporal_windows/:  ~/cs3244-env/bin/python dataset_code/561/export_561.py
Output: datasets/traditional_ml_561/
  features561_{W}s_{train,test}.csv   row_id, subject_id, fold, activity, exp, centre, padded,
                                      cov_own, cov_same_other, cov_different, cov_unlabelled, then 561 features
  feature_spec_561.csv                one row per feature: position, unique name, original name, signal, stat,
                                      domain, 2.56 s agreement with the official values (R^2, tag)
  manifest.json                       conventions (hapt561.CFG), window shift, row counts, file list
Same code and conventions at every window length; only N changes. Test windows use the same pipeline; nothing in the
pipeline was fitted on the test set.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code'))
sys.path.insert(0, str(ROOT / 'dataset_code/561'))
import hapt561 as H  # noqa: E402
from raw_windows import NAMES, load  # noqa: E402
from window_features import PHASE1_VAL  # noqa: E402

HAPT = ROOT / 'smartphone+based+recognition+of+human+activities+and+postural+transitions'
OUT = ROOT / 'datasets/traditional_ml_561'
SHIFT = -1
COLUMN_ROLES = {'features': 'f001_... to f561_... (df.columns[11:]) - the ONLY model inputs', 'metadata_never_inputs': ['row_id', 'exp', 'centre', 'padded'], 'analysis_only_leak_label': ['cov_own', 'cov_same_other', 'cov_different', 'cov_unlabelled'], 'labels_and_folds': ['activity', 'subject_id', 'fold'], 'note': 'exp + centre alone give macro-F1 0.38 (fixed activity order); cov_* are computed from labels'}
WINDOWS = {1.28: 64, 2.56: 128, 5.12: 256, 7.68: 384}
FOLD_OF = {s: k for k, v in enumerate(PHASE1_VAL) for s in v}
ORIG = [l.strip() for l in open(HAPT / 'features.txt') if l.strip()]
UNIQUE = [f'f{i:03d}_{n}' for i, n in enumerate(ORIG, 1)]   # features.txt names repeat; position makes them unique


def spec():
    ag = pd.read_csv(ROOT / 'dataset_code/561/agreement_2.56s.csv')
    rows = []
    for i, n in enumerate(ORIG):
        parts = n.split('-')
        sig = parts[0]
        stat = {'ropy': 'Entropy'}.get(parts[1], parts[1])
        rows.append({'position': i + 1, 'column': UNIQUE[i], 'original_name': n, 'signal': sig, 'stat': stat,
                     'domain': 'angle' if i >= 554 else ('frequency' if n.startswith('f') else 'time'),
                     'r2_vs_official_2.56s': round(ag.R2_heldout[i], 4) if pd.notna(ag.R2_heldout[i]) else None,
                     'agreement_tag': ag.tag[i]})
    df = pd.DataFrame(rows)
    assert (df.original_name == ag.feature).all()
    return df


def coverage(ds, anchors, N):
    rows = []
    for r in anchors.itertuples():
        lab, sid = ds.recs[r.exp, r.user]['lab'], ds.recs[r.exp, r.user]['sid']
        lo = max(r.centre + SHIFT - N // 2, 0)
        sl = slice(lo, r.centre + SHIFT + N // 2)
        l, s = lab[sl], sid[sl]
        rows.append(((s == r.seg).mean(), ((l == r.act) & (s != r.seg)).mean(), ((l != r.act) & (l > 0)).mean(),
                     (l == 0).mean()))
    return pd.DataFrame(rows, columns=['cov_own', 'cov_same_other', 'cov_different', 'cov_unlabelled'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = spec()
    sp.to_csv(OUT / 'feature_spec_561.csv', index=False)
    manifest = {'generator': 'dataset_code/561/export_561.py', 'conventions': dict(H.CFG), 'window_shift_samples': SHIFT,
                'windows_s': list(WINDOWS), 'files': {}, 'column_roles': COLUMN_ROLES}
    for split in ['train', 'test']:
        ds = load(split)                                   # anchors checked against y_/subject_id_<split>
        recs = {}
        for (e, u) in ds.recs:
            acc = np.loadtxt(HAPT / f'RawData/acc_exp{e:02d}_user{u:02d}.txt')
            gyro = np.loadtxt(HAPT / f'RawData/gyro_exp{e:02d}_user{u:02d}.txt')
            recs[e, u] = H.signals(acc, gyro)
        a = ds.anchors
        n_rec = a.apply(lambda r: ds.recs[r.exp, r.user]['n'], axis=1).to_numpy()
        for s, N in WINDOWS.items():
            X = H.features_561(H.windows(recs, a, N, SHIFT))
            assert X.shape == (len(a), 561) and np.isfinite(X).all(), (split, s)
            start = a.centre.to_numpy() + SHIFT - N // 2
            meta = pd.DataFrame({'row_id': np.arange(len(a)), 'subject_id': a.user.to_numpy(),
                                 'fold': a.user.map(FOLD_OF).fillna(-1).astype(int).to_numpy() if split == 'train'
                                 else -1,
                                 'activity': a.activity.to_numpy(), 'exp': a.exp.to_numpy(), 'centre': a.centre.to_numpy(),
                                 'padded': ((start < 0) | (start + N > n_rec)).astype(int)})
            df = pd.concat([meta, coverage(ds, a, N), pd.DataFrame(X, columns=UNIQUE)], axis=1)
            name = f'features561_{s}s_{split}.csv'
            df.to_csv(OUT / name, index=False, float_format='%.10g')
            manifest['files'][name] = {'rows': len(df), 'padded_rows': int(meta.padded.sum())}
            print(f'wrote {name}: {df.shape}, padded rows {int(meta.padded.sum())}')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def verify(manifest):
    print()
    y_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/y_{sp}.txt', dtype=int) for sp in ['train', 'test']}
    s_off = {sp: np.loadtxt(HAPT / f'{sp.title()}/subject_id_{sp}.txt', dtype=int) for sp in ['train', 'test']}
    for name in manifest['files']:
        sp = 'train' if '_train' in name else 'test'
        df = pd.read_csv(OUT / name)
        X = df[UNIQUE].to_numpy()
        assert list(df.columns[11:]) == UNIQUE
        assert np.array_equal(df.activity, np.array(NAMES, dtype=object)[y_off[sp] - 1])
        assert np.array_equal(df.subject_id, s_off[sp])
        assert np.isfinite(X).all()
        cov = df[['cov_own', 'cov_same_other', 'cov_different', 'cov_unlabelled']].sum(1)
        assert np.allclose(cov, 1)
        if sp == 'train':
            assert [set(df.subject_id[df.fold == k]) for k in range(5)] == PHASE1_VAL
        else:
            assert (df.fold == -1).all() and not set(df.subject_id) & set().union(*PHASE1_VAL)
        print(f'OK  {name}: {len(df)} rows, labels/subjects = official, folds right, finite, coverage sums to 1')
    # the exported 2.56 s train file must equal the validated build exactly (to CSV precision)
    import validate_561 as V
    ref, _ = V.build(shift=SHIFT)
    got = pd.read_csv(OUT / 'features561_2.56s_train.csv')[UNIQUE].to_numpy()
    rel = np.abs(got - ref).max() / max(np.abs(ref).max(), 1)
    assert np.allclose(got, ref, rtol=1e-8, atol=1e-12), rel
    print('OK  features561_2.56s_train.csv equals the validated 2.56 s build')
    print('\nALL FILES WRITTEN, RELOADED AND VERIFIED')


if __name__ == '__main__':
    verify(main())
