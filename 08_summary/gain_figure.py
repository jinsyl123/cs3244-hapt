"""Key Findings slide: each model's best window and its gain over its own 2.56 s window, drawn as an arrow from
2.56 s (hollow dot) to the best window (filled dot), for all 12 classes and for transitions only.

Each model is compared only with itself (same features, tuning and training; only the window changes), so no
cross-family contest is implied. Plots fixed validation numbers only (no models are run):
- SVM alone, 2.56 -> 5.12 s (its best window): ../06_window_tuning/Window_Tuning_SVM.ipynb section 3
  (macro recall 0.8505 -> 0.9205; transition macro recall 0.7543 -> 0.8865).
- ConvGRU on the same 7,767 official rows, 2.56 -> 7.68 s (its best window): ../07_convgru/RESULTS.md,
  run 3b (2.56 s, 1 seed, zero-phase) -> run 2 (7.68 s, causal, mean of 3 seeds) (macro recall 0.861 -> 0.934;
  transitions 0.790 -> 0.910). The signals differ between the two runs; like for like (run 3b -> run 2z, both
  zero-phase) the gain is larger (0.861 -> 0.949), so this arrow is conservative.
Run from this folder:  python gain_figure.py   ->  figures/fig_gain.png
The committed image uses the slide font: set FONT_DIR to a folder of Poppins .ttf files (otherwise DejaVu Sans).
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
matplotlib.rcParams.update({'font.family': ['Poppins', 'DejaVu Sans'] if HAS_POPPINS else 'DejaVu Sans', 'font.size': 16,
                            'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#333333',
                            'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
import matplotlib.pyplot as plt  # noqa: E402

GREY, BLUE = '#8a939d', '#084cb7'
MODELS = {  # name: (best window, (2.56 s, best) all classes, (2.56 s, best) transitions, colour)
    'SVM': ('5.12 s', (0.8505, 0.9205), (0.7543, 0.8865), GREY),
    'ConvGRU': ('7.68 s', (0.861, 0.934), (0.790, 0.910), BLUE),
}
PANELS = [('All 12 classes', 1, (0.765, 1.005), [0.80, 0.85, 0.90, 0.95, 1.00]),
          ('Transitions only', 2, (0.655, 0.995), [0.70, 0.75, 0.80, 0.85, 0.90, 0.95])]
SHOWN = {0.8505: '0.851', 0.9205: '0.921', 0.7543: '0.754', 0.8865: '0.887'}  # as printed on the slides

def fmt(v):
    return SHOWN.get(v, f'{v:.3f}')

fig, axes = plt.subplots(2, 1, figsize=(9, 6.4))
for ax, (title, col, xlim, ticks) in zip(axes, PANELS):
    for row, (name, spec) in enumerate(reversed(list(MODELS.items()))):  # SVM on top
        best, (lo, hi), colour = spec[0], spec[col], spec[3]
        text = colour if colour == BLUE else '#555555'
        ax.annotate('', xy=(hi, row), xytext=(lo, row), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color=colour, lw=3.5, mutation_scale=22, shrinkA=9, shrinkB=11))
        ax.plot([lo], [row], 'o', ms=14, mfc='white', mec=colour, mew=3, zorder=3)
        ax.plot([hi], [row], 'o', ms=16, mfc=colour, mec=colour, zorder=3)
        ax.annotate(f'2.56 s: {fmt(lo)}', (lo, row), textcoords='offset points', xytext=(-14, 0), ha='right',
                    va='center', fontsize=12.5, color='#555555')
        ax.annotate(f'{best}: {fmt(hi)}', (hi, row), textcoords='offset points', xytext=(15, 0), ha='left',
                    va='center', fontsize=13, color=text, fontweight='bold')
        ax.text((lo + hi) / 2, row + 0.1, f'+{hi - lo:.2f}', ha='center', va='bottom', fontsize=17,
                fontweight='bold', color=text)
    ax.set_yticks([0, 1], ['ConvGRU', 'SVM'], fontsize=15)
    for t, c in zip(ax.get_yticklabels(), [BLUE, '#555555']):
        t.set_color(c); t.set_fontweight('bold')
    ax.set_ylim(-0.55, 1.6)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks, [f'{t:.2f}' for t in ticks])
    ax.set_title(title, loc='left', fontsize=15, color='#333333', pad=2)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=11, colors='#777777')
    ax.grid(axis='x', alpha=0.2)
axes[1].set_xlabel('Validation macro recall', fontsize=13, color='#555555')
fig.text(0.5, -0.01, 'Hollow dot = 2.56 s (official window); filled dot = the model\'s best window; +gain = best minus 2.56 s.\n'
         'Validation, 5-fold CV by subject, 7,767 official rows. Each model vs itself. ConvGRU 2.56 s: 1 seed; best: mean of 3 seeds.',
         ha='center', va='top', fontsize=10.5, color='#555555', linespacing=1.5)
fig.tight_layout(h_pad=1.2)

if __name__ == '__main__':
    out = HERE / 'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'fig_gain.png')
    print('saved', out / 'fig_gain.png')
