"""Build data/processed/hapt_{train,test}.csv from the raw UCI HAPT download.

    python data/build_csv.py

Reads data/raw/hapt/ (made by data/get_hapt.sh) and writes one CSV per split:
subject_id, activity_id, activity, then the 561 features in features.txt order.
Row order is kept exactly as in the UCI files (by subject, in time order).

features.txt repeats 14 names 3 times each (the axis index was never incremented).
Those columns get their 0-based feature position appended, e.g. tBodyAcc-ropy-1_22.
"""
from collections import Counter
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent
RAW = DATA / 'raw' / 'hapt'
OUT = DATA / 'processed'


def feature_names():
    names = [line.split()[0] for line in (RAW / 'features.txt').read_text().splitlines() if line.strip()]
    counts = Counter(names)
    return [f'{n}_{i}' if counts[n] > 1 else n for i, n in enumerate(names)]


def build(split, names, labels):
    d = RAW / split.capitalize()
    X = pd.read_csv(d / f'X_{split}.txt', sep=r'\s+', header=None, names=names, dtype=float)
    y = pd.read_csv(d / f'y_{split}.txt', header=None).iloc[:, 0]
    s = pd.read_csv(d / f'subject_id_{split}.txt', header=None).iloc[:, 0]
    assert len(X) == len(y) == len(s), split
    df = pd.concat([pd.DataFrame({'subject_id': s, 'activity_id': y, 'activity': y.map(labels)}), X], axis=1)
    assert df['activity'].notna().all(), split
    return df


def main():
    if not (RAW / 'features.txt').exists():
        raise SystemExit(f'Raw data not found in {RAW}. Run: bash data/get_hapt.sh')
    names = feature_names()
    assert len(names) == 561 and len(set(names)) == 561
    labels = {int(i): n for i, n in (l.split() for l in (RAW / 'activity_labels.txt').read_text().splitlines() if l.strip())}
    OUT.mkdir(exist_ok=True)
    for split in ('train', 'test'):
        df = build(split, names, labels)
        df.to_csv(OUT / f'hapt_{split}.csv', index=False)
        print(f'{split}: {df.shape} -> {OUT / f"hapt_{split}.csv"}')


if __name__ == '__main__':
    main()
