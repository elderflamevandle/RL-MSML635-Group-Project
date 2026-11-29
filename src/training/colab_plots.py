"""Progress plots that can be viewed before a long run finishes."""
import json
from pathlib import Path


def plot_progress(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    def read(name):
        path = output / name
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    training = read('training_metrics.jsonl')
    validation = read('validation_history.jsonl')
    training = sorted({r['step']: r for r in training}.values(), key=lambda r: r['step'])
    validation = sorted({r['step']: r for r in validation}.values(), key=lambda r: r['step'])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (training, [('reward', 'Reward'), ('reward_std', 'Within-group std')], 'Training reward and contrast'),
        (training, [('grad_norm', 'Gradient norm')], 'Policy update signal'),
        (validation, [('balanced_accuracy', 'Balanced accuracy'), ('em_answerable', 'Answer EM'),
                      ('abstention_unanswerable', 'Fallback accuracy')], 'Fixed validation probe'),
        # dapo_post_filter_zero_std appears only on DAPO runs; GRPO runs plot three lines.
        (training, [('frac_reward_zero_std', 'Zero-variance groups'),
                    ('dapo_post_filter_zero_std', 'Zero-variance after resampling'),
                    ('completions/clipped_ratio', 'Truncated completions'),
                    ('rollout_format_valid_rate', 'Valid format')], 'Training output health'),
    ]
    for i, (ax, (records, keys, title)) in enumerate(zip(axes.flat, panels)):
        for key, label in keys:
            points = [(r['step'], r[key]) for r in records if isinstance(r.get(key), (int, float))]
            if points:
                ax.plot(*zip(*points), marker='.', label=label)
        ax.set(title=title, xlabel='Optimizer step')
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, 'Awaiting telemetry', transform=ax.transAxes, ha='center')
        if i >= 2:
            ax.set_ylim(-.02, 1.02)
    fig.tight_layout()
    fig.savefig(output / 'progress.png', dpi=140)
    plt.close(fig)


def plot_baseline(baseline):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    baseline = Path(baseline)
    metrics = json.loads((baseline / 'metrics.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    keys = ['em_answerable', 'abstention_unanswerable', 'balanced_accuracy']
    bars = axes[0].bar(['Answer EM', 'Fallback accuracy', 'Balanced accuracy'],
                       [metrics[key] for key in keys], color='#3569ad')
    axes[0].bar_label(bars, fmt='%.3f', padding=3)
    axes[0].set(title=f"Held-out performance (n={metrics['n']})", ylim=(0, 1.15))
    classes = ['answerable', 'unanswerable']
    bottom = [0, 0]
    for key, color in zip(['evidence', 'llm', 'invalid'], ['#3569ad', '#3c956a', '#c65050']):
        values = [metrics['routing_by_class'][c][key] for c in classes]
        axes[1].bar(classes, values, bottom=bottom, color=color, label=key)
        bottom = [a + b for a, b in zip(bottom, values)]
    axes[1].set(title='Routing by answerability', ylim=(0, 1.15))
    axes[1].legend(fontsize=8)
    bars = axes[2].bar(['Valid format', 'Truncated'],
                       [metrics['format_valid_rate'], metrics['truncated_rate']],
                       color=['#3c956a', '#c65050'])
    axes[2].bar_label(bars, fmt='%.3f', padding=3)
    axes[2].set(title='Completion health', ylim=(0, 1.15))
    fig.tight_layout()
    fig.savefig(baseline / 'baseline_diagnostics.png', dpi=140)
    plt.close(fig)
