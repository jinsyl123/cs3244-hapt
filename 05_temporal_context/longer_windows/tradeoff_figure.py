"""Key Findings slide: validation macro recall against look-ahead delay, for each model family and window length.

Plots fixed numbers only (no models are run). Every number comes from the team's final notebooks:
- SVM alone and SVM + Viterbi (L=2): Window_Tuning_SVM.ipynb section 3 (nested 5-fold CV by subject, rebuilt features).
- ConvGRU on the same 7,767 official rows: 1_ConvGRU_train_evaluate.ipynb, run 3b (2.56 s, 1 seed, zero-phase),
  run 5 (5.12 s) and run 2 (7.68 s) (mean of 3 seeds, causal signals).
Look-ahead = seconds of signal after the window's centre that the system needs before it can decide:
half the window, plus 2.56 s for Viterbi with L=2 (2 windows of 1.28 s stride). Equivalently, the notebook's
"extra delay" column + 1.28 s.
Run from this folder:  python tradeoff_figure.py   ->  figures/fig_tradeoff.png
"""
import os
from pathlib import Path

import matplotlib
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
if os.environ.get('FONT_DIR'):
    for f in Path(os.environ['FONT_DIR']).glob('*.ttf'):
        font_manager.fontManager.addfont(str(f))
HAS_POPPINS = any(f.name == 'Poppins' for f in font_manager.fontManager.ttflist)
matplotlib.rcParams.update({'font.family': 'Poppins' if HAS_POPPINS else 'DejaVu Sans', 'font.size': 16,
                            'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#333333',
                            'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
import matplotlib.pyplot as plt  # noqa: E402

WINDOWS = ['2.56 s', '5.12 s', '7.68 s']
SYSTEMS = {  # name: (look-ahead in s, validation macro recall, colour)
    'SVM alone': ([1.28, 2.56, 3.84], [0.851, 0.921, 0.886], '#9aa3ad'),
    'SVM + Viterbi': ([3.84, 5.12, 6.40], [0.913, 0.934, 0.903], '#e61e28'),
    'ConvGRU (same rows)': ([1.28, 2.56, 3.84], [0.861, 0.916, 0.934], '#084cb7'),
}

fig, ax = plt.subplots(figsize=(10, 6))
LABEL = {  # the few values shown: each family's best point, and the team's final SVM system (2.56 s + Viterbi)
    ('SVM alone', 1): (-0.28, 0.006, 'right'), ('ConvGRU (same rows)', 2): (0.0, 0.009, 'center'),
    ('SVM + Viterbi', 0): (-0.14, 0.0, 'right'), ('SVM + Viterbi', 1): (0.0, 0.009, 'center')}
for name, (x, y, col) in SYSTEMS.items():
    ax.plot(x, y, '-', color=col, lw=3, zorder=2, label=name)
    for i, (xi, yi) in enumerate(zip(x, y)):
        hollow = name.startswith('ConvGRU') and i == 0          # 2.56 s ConvGRU: 1 seed, zero-phase signals
        ax.scatter(xi, yi, s=110, zorder=3, color='white' if hollow else col, edgecolor=col, linewidth=2.5)
        if (name, i) in LABEL:
            dx, dy, ha = LABEL[name, i]
            ax.text(xi + dx, yi + dy, f'{yi:.3f}', ha=ha, va='center', fontsize=15, color=col, fontweight='bold')
        if name == 'SVM + Viterbi':                               # its window lengths, next to each point
            ax.text(xi + (0.1 if i == 0 else 0.0), yi - 0.008, WINDOWS[i], ha='left' if i == 0 else 'center', va='top',
                    fontsize=12, color=col)
for xi, w in zip([1.28, 2.56, 3.84], WINDOWS):                    # shared window lengths of the single-window models
    ax.text(xi, 0.8065, w, ha='center', fontsize=12, color='#555555')
ax.axvline(3.84, ymin=0.12, color='#333333', ls=':', lw=1.5, zorder=1)
ax.text(3.92, 0.866, 'same 3.8 s\nlook-ahead', ha='left', va='center', fontsize=12, color='#333333')
ax.legend(loc='lower right', frameon=False, fontsize=14)
ax.set_xlim(0.8, 7.2)
ax.set_ylim(0.80, 0.955)
ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
ax.set_xlabel('Look-ahead: seconds after the window centre before a decision')
ax.set_ylabel('Validation macro recall')
fig.text(0.5, -0.07,
         'Grey labels: window length (SVM alone, ConvGRU). 5-fold CV by subject on the 7,767 official training rows; axis starts at 0.80.\n'
         'SVM: rebuilt features (0.851 at 2.56 s vs 0.868 official), settings tuned at 2.56 s only; one fit about 15 s on a laptop CPU.\n'
         'ConvGRU: mean of 3 seeds, with augmentation, trained on a GPU; hollow point = 1 seed.',
         ha='center', va='top', fontsize=11, color='#555555', linespacing=1.5)

if __name__ == '__main__':
    out = HERE / 'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'fig_tradeoff.png')
    print('saved', out / 'fig_tradeoff.png')
