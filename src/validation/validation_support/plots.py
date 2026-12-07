"""Validation-only plots built from freshly computed metrics."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1] / 'outputs/.matplotlib'))


def plot_comparison(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names = list(results)
    labels = [name.replace('_', ' ') for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    for i, name in enumerate(names):
        values = [results[name][key] for key in ['em_answerable','abstention_unanswerable','balanced_accuracy']]
        x = np.arange(3) + (i - (len(names) - 1) / 2) * (.8 / len(names))
        bars = axes[0].bar(x, values, .8 / len(names), label=labels[i])
        if len(names) <= 3: axes[0].bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
    axes[0].set(xticks=range(3), xticklabels=['Answer EM','Abstention','Balanced accuracy'], ylim=(0,1.15), title='Live validation performance')
    axes[0].legend(fontsize=8)
    for i, name in enumerate(names):
        axes[1].bar(i, results[name]['format_valid_rate'], color='#45896e')
    axes[1].set(xticks=range(len(names)), xticklabels=labels, ylim=(0,1.15), title='Format validity')
    bottom = np.zeros(len(names))
    for path, color in [('evidence','#3569ad'),('llm','#3c956a'),('invalid','#c65050')]:
        values = [results[name]['path_shares'][path] for name in names]
        axes[2].bar(range(len(names)), values, bottom=bottom, color=color, label=path)
        bottom += values
    axes[2].set(xticks=range(len(names)), xticklabels=labels, ylim=(0,1.15), title='Response routes')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.15);ax.set_axisbelow(True)
        if len(names) > 3: ax.tick_params(axis='x',labelrotation=40)
    first = next(iter(results.values()))
    scope = 'Validation subset' if first.get('subset') else 'Full retained validation'
    fig.suptitle(f"{scope} (n={first['n']})")
    fig.tight_layout(rect=(0, 0, 1, .92))
    output = Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches='tight');plt.close(fig)
    return output
