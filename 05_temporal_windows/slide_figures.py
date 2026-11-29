"""Numbers and figures for the temporal-window slides (Why Look Beyond 2.56 s? / Longer Windows / Can We Trust the Rebuilt Data?).

Training set only: the 9 test subjects are never loaded. Folds = the `fold` column of the 561 CSVs (5 subject folds).
Run from this folder:  python slide_figures.py   ->  figures/*.png  (about 2 min)
Optional: set FONT_DIR to a folder of Poppins .ttf files to match the slide font.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
HAPT = HERE.parent / 'data/raw/hapt'                        # repo-root data/, see data/README.md
CSV = HERE.parent / 'data/rebuilt_windows/traditional_ml_561'
OUT = HERE / 'figures'
FS, WINDOW = 50, 2.56
NAMES = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING',
         'STAND_TO_SIT', 'SIT_TO_STAND', 'SIT_TO_LIE', 'LIE_TO_SIT', 'STAND_TO_LIE', 'LIE_TO_STAND']
TRANSITIONS = NAMES[6:]
NICE = {'STAND_TO_SIT': 'Stand-to-Sit', 'SIT_TO_STAND': 'Sit-to-Stand', 'SIT_TO_LIE': 'Sit-to-Lie',
        'LIE_TO_SIT': 'Lie-to-Sit', 'STAND_TO_LIE': 'Stand-to-Lie', 'LIE_TO_STAND': 'Lie-to-Stand'}
# mirror pairs: same lying posture, same direction (both end lying / both start lying)
MIRROR = {('STAND_TO_LIE', 'SIT_TO_LIE'), ('SIT_TO_LIE', 'STAND_TO_LIE'),
          ('LIE_TO_STAND', 'LIE_TO_SIT'), ('LIE_TO_SIT', 'LIE_TO_STAND')}
BLUE, MIDBLUE, PALE, YELLOW, RED, DARK = '#084cb7', '#5b7fc4', '#a9bfe6', '#f3e26b', '#e61e28', '#333333'
CITE = ('Data: Reyes-Ortiz et al., Transition-Aware Human Activity Recognition Using Smartphones, '
        'Neurocomputing 171 (2016) 754-767, UCI dataset 341')

if os.environ.get('FONT_DIR'):
    for f in Path(os.environ['FONT_DIR']).glob('*.ttf'):
        font_manager.fontManager.addfont(str(f))
HAS_POPPINS = any(f.name == 'Poppins' for f in font_manager.fontManager.ttflist)
matplotlib.rcParams.update({'font.family': 'Poppins' if HAS_POPPINS else 'DejaVu Sans', 'font.size': 16, 'axes.spines.top': False,
                            'axes.spines.right': False, 'axes.edgecolor': DARK, 'savefig.dpi': 200,
                            'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
import matplotlib.pyplot as plt  # noqa: E402


def train_table():
    """Metadata of the 7,767 official training rows (same order as X_train.txt / y_train.txt) and their folds."""
    return pd.read_csv(CSV / 'features561_2.56s_train.csv', usecols=range(11))


def labels(train_only=True):
    lab = pd.read_csv(HAPT / 'RawData/labels.txt', sep=r'\s+', header=None, names=['exp', 'user', 'act', 'start', 'end'])
    if train_only:
        lab = lab[lab.user.isin(np.unique(np.loadtxt(HAPT / 'Train/subject_id_train.txt')))]
    return lab


# ---------- slide 15: why look beyond 2.56 s ----------
def durations():
    """Duration of every labelled transition segment (training subjects; end sample inclusive)."""
    lab = labels()
    lab = lab[lab.act >= 7].assign(activity=lambda d: [NAMES[a - 1] for a in d.act],
                                   seconds=lambda d: (d.end - d.start + 1) / FS)
    table = (lab.groupby('activity').seconds
                .agg(segments='size', median='median', longer_than_window=lambda s: (s > WINDOW).mean())
                .sort_values('median'))
    return lab, table


def fig_durations(table):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh([NICE[a] for a in table.index], table['median'], color=RED, height=0.6)
    for i, v in enumerate(table['median']):
        ax.text(v + 0.08, i, f'{v:.1f} s', va='center', fontsize=16, fontweight='bold', color=DARK)
    ax.axvline(WINDOW, color=BLUE, lw=3, ls='--')
    ax.text(WINDOW + 0.1, len(table) - 0.45, '2.56 s window', color=BLUE, fontsize=16, fontweight='bold', va='bottom')
    ax.set_title('MOST TRANSITIONS OUTLAST THE WINDOW', color=BLUE, fontsize=20, pad=24)
    ax.set_xlim(0, 5.6)
    ax.set_ylim(-0.6, len(table) - 0.1)
    ax.tick_params(axis='y', labelsize=17)
    ax.set_xlabel('Median duration of the movement (s)')
    fig.text(0.5, -0.1, 'Training subjects; segment durations from the HAPT labels (labels.txt)', ha='center',
             fontsize=11, color='#555555')
    return fig


def mirror_pairs():
    """Out-of-fold errors of the final LogReg / SVM settings on the official 561 features, train set only."""
    meta = train_table()
    X = np.loadtxt(HAPT / 'Train/X_train.txt')
    y = meta.activity.to_numpy()
    models = {'LogReg (C=0.1, balanced)': make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000)),
              'SVM (RBF, C=30, gamma=0.01)': SVC(kernel='rbf', C=30, gamma=0.01)}
    summary, pairs = [], {}
    for name, model in models.items():
        pred = np.empty(len(y), dtype=object)
        for k in range(5):
            fit, val = meta.fold != k, meta.fold == k
            pred[val.to_numpy()] = model.fit(X[fit], y[fit]).predict(X[val])
        cm = pd.DataFrame(confusion_matrix(y, pred, labels=NAMES), index=NAMES, columns=NAMES)
        err = [(a, b, cm.loc[a, b], (a, b) in MIRROR) for a in TRANSITIONS for b in NAMES if a != b and cm.loc[a, b]]
        err = pd.DataFrame(err, columns=['actual', 'predicted', 'count', 'mirror_pair']).sort_values('count', ascending=False)
        total, mirror = err['count'].sum(), err.loc[err.mirror_pair, 'count'].sum()
        summary.append({'model': name, 'misclassified transition windows': total, 'mirror pairs': mirror,
                        'share': round(mirror / total, 3)})
        pairs[name] = err.reset_index(drop=True)
    return pd.DataFrame(summary), pairs


# ---------- slide 16: what each window length sees ----------
EXAMPLE_ROW = 2213          # a STAND_TO_LIE training row with standing before and lying after (subject 11, experiment 23)


def fig_timeline(row=EXAMPLE_ROW):
    r = train_table().iloc[row]
    acc = np.loadtxt(HAPT / f'RawData/acc_exp{r.exp:02d}_user{r.subject_id:02d}.txt')
    lab = np.zeros(len(acc), int)
    for s in labels().query('exp == @r.exp and user == @r.subject_id').itertuples():
        lab[s.start - 1:s.end] = s.act
    c = r.centre - 1                                   # the 561 windows start one sample early (shift -1)
    lo, hi = c - 300, c + 300
    t = (np.arange(lo, hi) - c) / FS
    g = acc[lo:hi]
    axis = int(np.argmax(g.max(0) - g.min(0)))         # the axis that changes most with posture
    fig, ax = plt.subplots(figsize=(11, 5.4))
    seg = lab[lo:hi]
    edges = np.flatnonzero(np.diff(seg)) + 1
    short = {5: 'Standing', 6: 'Lying', 11: 'Stand-to-Lie'}
    for s, e in zip(np.r_[0, edges], np.r_[edges, len(seg)]):
        a = seg[s]
        ax.axvspan(t[s], t[e - 1], color=RED if a >= 7 else (YELLOW if a in (4, 5, 6) else '#eeeeee'),
                   alpha=0.35 if a >= 7 else 0.45, lw=0)
        if a in short and e - s > 60:
            ax.text((t[s] + t[e - 1]) / 2, -0.15, short[a], transform=ax.get_xaxis_transform(), ha='center', va='top',
                    fontsize=17, fontweight='bold', color=DARK)
    ax.plot(t, g[:, axis], color='#222222', lw=2.2)
    ax.set_xlim(t[0], t[-1])
    lo_y, hi_y = g[:, axis].min(), g[:, axis].max()
    span = hi_y - lo_y
    ax.set_ylim(lo_y - 0.05 * span, hi_y + 0.95 * span)
    for k, (secs, n) in enumerate({1.28: 64, 2.56: 128, 5.12: 256, 7.68: 384}.items()):
        y = hi_y + (0.18 + 0.19 * k) * span
        official = secs == 2.56
        col = BLUE if official else MIDBLUE
        ax.annotate('', xy=(-n / 2 / FS, y), xytext=(n / 2 / FS, y),
                    arrowprops=dict(arrowstyle='|-|', color=col, lw=3.2 if official else 2.2, mutation_scale=6))
        ax.text(n / 2 / FS + 0.15, y, f'{secs} s' + ('  (official)' if official else ''), va='center', fontsize=18,
                color=col, fontweight='bold' if official else 'normal')
    ax.axvline(0, color=BLUE, ls=':', lw=1.5)
    ax.set_xlabel('Time from the window centre (s)', labelpad=48)
    ax.set_ylabel('Raw accelerometer (g)')
    ax.set_yticks([])
    fig.text(0.5, -0.24, f'HAPT raw recording, subject {r.subject_id}, experiment {r.exp}.\n{CITE}', ha='center',
             fontsize=10.5, color='#555555')
    return fig, dict(subject=int(r.subject_id), exp=int(r.exp), activity=r.activity, axis='xyz'[axis])


# ---------- Key Findings: what a transition window contains ----------
def context_shares():
    """Mean share of each transition window that is its own label, neighbouring activities or unlabelled samples,
    and the share of windows that are mostly neighbours (own label < 50%). Training transition rows, cov_* columns."""
    rows = []
    for w in ['1.28', '2.56', '5.12', '7.68']:
        t = pd.read_csv(CSV / f'features561_{w}s_train.csv', usecols=range(11)).query('activity in @TRANSITIONS')
        rows.append({'window (s)': float(w), 'own label': t.cov_own.mean(),
                     'neighbouring activities': (t.cov_same_other + t.cov_different).mean(),
                     'unlabelled': t.cov_unlabelled.mean(), 'mostly neighbours (own < 50%)': (t.cov_own < 0.5).mean()})
    return pd.DataFrame(rows).set_index('window (s)')


# ---------- slide 17: can we trust the rebuilt data? ----------
def trust_scores():
    """Same model and folds on the official vs our rebuilt 2.56 s features (team settings: LogReg C=0.1, balanced)."""
    meta = train_table()
    y = meta.activity.to_numpy()
    sets = {'Official 561': np.loadtxt(HAPT / 'Train/X_train.txt'),
            'Our rebuilt 561': pd.read_csv(CSV / 'features561_2.56s_train.csv').iloc[:, 11:].to_numpy()}
    rows = []
    for name, X in sets.items():
        for k in range(5):
            fit, val = (meta.fold != k).to_numpy(), (meta.fold == k).to_numpy()
            pred = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000)) \
                .fit(X[fit], y[fit]).predict(X[val])
            rec = pd.Series(recall_score(y[val], pred, labels=NAMES, average=None), index=NAMES)
            rows.append({'features': name, 'fold': k, 'macro recall': rec.mean(), 'transition recall': rec[TRANSITIONS].mean()})
    return pd.DataFrame(rows)


def fig_trust_scores(scores):
    m = scores.groupby('features', sort=False)[['macro recall', 'transition recall']].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    x = np.arange(2)
    for i, (name, col) in enumerate([('Official 561', '#9aa3ad'), ('Our rebuilt 561', BLUE)]):
        means = [m.loc[name, (s, 'mean')] for s in ['macro recall', 'transition recall']]
        sds = [m.loc[name, (s, 'std')] for s in ['macro recall', 'transition recall']]
        bars = ax.bar(x + (i - 0.5) * 0.36, means, 0.34, yerr=sds, color=col, capsize=6, label=name,
                      error_kw=dict(ecolor=DARK, lw=1.4))
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, 0.03, f'{v:.3f}', ha='center', va='bottom', color='white',
                    fontsize=17, fontweight='bold', rotation=90)
    ax.set_xticks(x, ['All 12 classes', 'Transitions only'], fontsize=16)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Validation recall (macro, 5-fold CV)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=14)
    fig.text(0.5, -0.14, 'LogReg C=0.1, balanced; validation = held-out training subjects (5 folds), test set not used;\nerror bars = std over folds', ha='center',
             fontsize=11, color='#555555')
    return fig


def agreement():
    spec = pd.read_csv(CSV / 'feature_spec_561.csv')
    counts = spec.agreement_tag.value_counts().reindex(['match', 'good', 'weak', 'fail']).fillna(0).astype(int)
    failed = spec.loc[spec.agreement_tag == 'fail', ['position', 'original_name', 'r2_vs_official_2.56s']]
    return counts, failed


def fig_agreement(counts):
    labels_ = ['Near-identical\n(R² ≥ 0.99)', 'Close\n(0.9–0.99)', 'Rough\n(0.5–0.9)', 'Not reproduced\n(< 0.5)']
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.bar(labels_, counts.to_numpy(), color=[BLUE, MIDBLUE, PALE, RED], width=0.6)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, str(v), ha='center', fontsize=22, fontweight='bold')
    ax.set_ylabel('Number of the 561 features')
    ax.set_ylim(0, counts.max() * 1.15)
    ax.tick_params(axis='x', labelsize=16)
    fig.text(0.5, -0.12, f'Rebuilt vs official X_train.txt at 2.56 s, per feature (held-out R² of a linear fit).\n{CITE}',
             ha='center', fontsize=10.5, color='#555555')
    return fig


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    _, table = durations()
    fig_durations(table).savefig(OUT / 'fig15_durations.png')
    print(table.round(2), '\n')
    summary, _ = mirror_pairs()
    print(summary, '\n')
    fig, info = fig_timeline()
    fig.savefig(OUT / 'fig16_timeline.png')
    print('timeline example:', info, '\n')
    scores = trust_scores()
    fig_trust_scores(scores).savefig(OUT / 'fig17_model_score.png')
    print(scores.groupby('features', sort=False)[['macro recall', 'transition recall']].agg(['mean', 'std']).round(3), '\n')
    counts, _ = agreement()
    fig_agreement(counts).savefig(OUT / 'fig17_agreement.png')
    print(counts.to_dict())
    print('saved to', OUT)
