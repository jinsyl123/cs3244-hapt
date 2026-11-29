"""Key Findings slide: how much a longer window helps each model, measured against its own 2.56 s window.

Each model is compared only with itself (same features, tuning and training; only the window changes), so no
cross-family contest is implied. Plots fixed validation numbers only (no models are run):
- SVM alone, 2.56 -> 5.12 s (its best window): ../06_window_tuning/Window_Tuning_SVM.ipynb section 3
  (macro recall 0.8505 -> 0.9205; transition macro recall 0.7543 -> 0.8865).
- ConvGRU on the same 7,767 official rows, 2.56 -> 7.68 s (its best window): ../07_convgru/RESULTS.md,
  run 3b (2.56 s, 1 seed, zero-phase) -> run 2 (7.68 s, causal, mean of 3 seeds) (macro recall 0.861 -> 0.934;
  transitions 0.790 -> 0.910). The signals differ between the two runs; like for like (run 3b -> run 2z, both
  zero-phase) the gain is larger (0.861 -> 0.949), so this bar is conservative.
Run from this folder:  python gain_figure.py   ->  figures/fig_gain.png
"""
import os
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
if os.environ.get('FONT_DIR'):
    for f in Path(os.environ['FONT_DIR']).glob('*.ttf'):
        font_manager.fontManager.addfont(str(f))
HAS_POPPINS = any(f.name == 'Poppins' for f in font_manager.fontManager.ttflist)
matplotlib.rcParams.update({'font.family': ['Poppins', 'DejaVu Sans'] if HAS_POPPINS else 'DejaVu Sans', 'font.size': 16,
                            'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#333333',
                            'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = ['All 12 classes', 'Transitions only']
MODELS = {  # name: ((before, after) for all classes, (before, after) for transitions, colour)
    'SVM: 2.56 → 5.12 s': ((0.8505, 0.9205), (0.7543, 0.8865), '#9aa3ad'),
    'ConvGRU: 2.56 → 7.68 s': ((0.861, 0.934), (0.790, 0.910), '#084cb7'),
}

SHOWN = {v: f'{v:.3f}' for m in MODELS.values() for pair in m[:2] for v in pair}
SHOWN.update({0.8505: '0.851', 0.9205: '0.921', 0.7543: '0.754', 0.8865: '0.887'})  # as printed on the slides

fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(len(GROUPS))
width = 0.34
for k, (name, (allc, trans, col)) in enumerate(MODELS.items()):
    gains = [allc[1] - allc[0], trans[1] - trans[0]]
    bars = ax.bar(x + (k - 0.5) * width, gains, width * 0.92, color=col, label=name)
    for b, g, (lo, hi) in zip(bars, gains, [allc, trans]):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.003, f'+{g:.2f}', ha='center', va='bottom', fontsize=20,
                fontweight='bold', color=col if col != '#9aa3ad' else '#555555')
        ax.text(b.get_x() + b.get_width() / 2, 0.004, f'{SHOWN[lo]}\n→ {SHOWN[hi]}', ha='center', va='bottom', fontsize=12,
                color='white', linespacing=1.2)
ax.set_xticks(x, GROUPS, fontsize=18)
ax.set_ylim(0, 0.16)
ax.set_yticks([0, 0.05, 0.10, 0.15])
ax.set_ylabel('Gain in validation macro recall')
ax.legend(loc='upper left', frameon=False, fontsize=15)
fig.text(0.5, -0.03, 'Each model vs its own 2.56 s window, up to its best window. Validation, 5-fold CV by subject on the '
         '7,767 official rows.\nConvGRU 2.56 s baseline: 1 seed; 7.68 s: mean of 3 seeds.', ha='center', va='top',
         fontsize=11, color='#555555', linespacing=1.5)

if __name__ == '__main__':
    out = HERE / 'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'fig_gain.png')
    print('saved', out / 'fig_gain.png')
