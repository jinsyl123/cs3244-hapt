"""Practical check: same model + folds on official 561 vs our recreated 561 at 2.56 s (train CV only, test untouched)."""
import sys
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dataset_code')); sys.path.insert(0, str(ROOT / 'dataset_code/561'))
import validate_561 as V  # noqa: E402
from window_features import get_folds, scores, NAMES  # noqa: E402

ours, anchors = V.build(shift=-1)
official = np.loadtxt(V.HAPT / 'Train/X_train.txt')
y = np.array(NAMES, dtype=object)[anchors['act'].to_numpy() - 1]
folds = get_folds(anchors['user'].to_numpy())
MODELS = {'LogReg': make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000)),
          'SVM linear': make_pipeline(StandardScaler(), SVC(kernel='linear', class_weight='balanced'))}
for m, model in MODELS.items():
    for name, X in [('official 561', official), ('recreated 561', ours)]:
        pred = np.empty(len(y), dtype=object)
        for tr, va in folds:
            pred[va] = clone(model).fit(X[tr], y[tr]).predict(X[va])
        s = scores(y, pred)
        print(f'{m:10s} {name:14s} macro-F1 {s["macro-F1"]:.3f}  basic {s["basic macro-F1"]:.3f}  transition {s["transition macro-F1"]:.3f}')
