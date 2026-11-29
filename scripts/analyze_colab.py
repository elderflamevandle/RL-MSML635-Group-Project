"""Build plots and a paired baseline comparison from saved Colab artifacts.

Works without CUDA; no model execution. Missing telemetry remains missing.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.training.colab_support import event, write_json


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def paired_comparison(before, after, seed=0, bootstrap=2000):
    import numpy as np
    a = {r['sample_id']: r for r in before}
    b = {r['sample_id']: r for r in after}
    if len(a) != len(before) or len(b) != len(after) or a.keys() != b.keys():
        raise ValueError('Paired comparison requires unique, identical validation sample IDs')
    rows = []
    for key, old in a.items():
        new = b[key]
        if old['is_answerable'] != new['is_answerable']:
            raise ValueError('Answerability labels changed between evaluations')
        answerable = old['is_answerable']
        score = lambda r: float(r['em']) if answerable else float(r['path'] == 'llm')
        delta = score(new) - score(old)
        rows.append(dict(sample_id=key, is_answerable=answerable,
                         question=new.get('question', ''), gold_answer=new.get('gold_answer', ''),
                         before_path=old['path'], after_path=new['path'],
                         before_answer=old['answer'], after_answer=new['answer'],
                         before_score=score(old), after_score=score(new), delta=delta,
                         response_changed=old['raw_response'] != new['raw_response']))
    groups = [np.array([r['delta'] for r in rows if r['is_answerable'] == label])
              for label in (True, False)]
    if any(len(g) == 0 for g in groups):
        raise ValueError('Paired balanced accuracy needs both answerability classes')
    rng = np.random.default_rng(seed)
    draws = sum(rng.choice(g, size=(bootstrap, len(g)), replace=True).mean(axis=1)
                for g in groups) / 2
    summary = dict(n=len(rows), changed_responses=sum(r['response_changed'] for r in rows),
                   improved=sum(r['delta'] > 0 for r in rows), regressed=sum(r['delta'] < 0 for r in rows),
                   unchanged=sum(r['delta'] == 0 for r in rows),
                   balanced_accuracy_delta=float(sum(g.mean() for g in groups) / 2),
                   paired_bootstrap_95_ci=[float(x) for x in np.quantile(draws, [0.025, 0.975])],
                   bootstrap_draws=bootstrap, seed=seed)
    return rows, summary


def load_training(run):
    history = read_jsonl(run / 'training_metrics.jsonl')
    if history:
        return history
    state = run / 'trainer_state.json'
    if not state.exists():
        checkpoints = list(run.glob('checkpoint-*/trainer_state.json'))
        state = max(checkpoints, key=lambda p: int(p.parent.name.split('-')[-1])) if checkpoints else None
    return json.loads(state.read_text()).get('log_history', []) if state and state.exists() else []


def analyze(baseline, run, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    baseline, run, output = Path(baseline), Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bm = json.loads((baseline / 'metrics.json').read_text())
    am = json.loads((run / 'evaluation/metrics.json').read_text())
    checked = ['split_sha256', 'prompt_protocol', 'max_prompt_length', 'max_new_tokens', 'inference_dtype']
    verified = all(key in bm and key in am for key in checked)
    for key in checked:
        if key in bm and key in am and bm[key] != am[key]:
            raise ValueError(f'Baseline/final evaluation mismatch: {key}')
    before = read_jsonl(baseline / 'predictions.jsonl')
    after = read_jsonl(run / 'evaluation/predictions.jsonl')
    paired, summary = paired_comparison(before, after)
    summary['evaluation_protocol_verified'] = verified
    with (output / 'paired_predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    history = load_training(run)
    validation = read_jsonl(run / 'validation_history.jsonl')
    # Repeated step after a resume should have one plotted value, keeping the latest.
    validation = sorted({r['step']: r for r in validation}.values(), key=lambda r: r['step'])
    history = sorted({r['step']: r for r in history if 'loss' in r}.values(), key=lambda r: r['step'])
    warnings = []
    if not verified:
        warnings.append('Legacy results lack full prompt/split metadata; evaluation protocol equivalence is unverified.')
    if summary['n'] < 100:
        warnings.append('Small validation set: paired intervals and apparent changes are only exploratory.')
    if not summary['changed_responses']:
        warnings.append('Every saved response is identical to baseline; no observed behavioral impact from RL.')
    if history and all(r.get('grad_norm') == 0 for r in history):
        warnings.append('All logged gradients are zero; no effective policy updates are evidenced.')
    if history and all(r.get('completions/clipped_ratio') == 1 for r in history):
        warnings.append('All logged training completions hit the token limit.')
    status_path = run / 'run_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    dapo = status.get('dapo') or {}
    if dapo.get('exhausted_attempts'):
        warnings.append(
            f"Dynamic sampling exhausted its resample budget on {dapo['exhausted_attempts']} of "
            f"{dapo['generation_batches']} generation batches; those groups contributed no gradient.")
    if dapo.get('extra_generation_fraction'):
        warnings.append(
            f"Dynamic sampling discarded {dapo['discarded_groups']} of {dapo['generated_groups']} "
            f"generated groups ({dapo['extra_generation_fraction']:.0%} of generation spent on "
            'groups that were thrown away). Wall-clock cost is not comparable to a GRPO run '
            'of the same step count.')
    if status.get('reward') and status.get('optimizer'):
        summary['optimizer'] = status['optimizer']
        summary['reward'] = status['reward']
    if dapo:
        summary['dapo_sampling'] = {k: v for k, v in dapo.items() if k != 'settings'}
    write_json(output / 'comparison.json', summary)
    if not history:
        warnings.append('No training telemetry found; training curves are unavailable.')
    colors = ['#3569ad', '#da7a32']
    figures = []
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=150, bbox_inches='tight')
        plt.close(fig)
        figures.append(name)
    def lines(ax, records, keys, title, ylabel):
        plotted = False
        for key, label in keys:
            points = [(r['step'], r[key]) for r in records if isinstance(r.get(key), (int, float))]
            if points:
                ax.plot(*zip(*points), label=label, marker='.' if len(points) < 15 else None)
                plotted = True
        ax.set(title=title, xlabel='Optimizer step', ylabel=ylabel)
        ax.grid(alpha=.2)
        if plotted:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, 'Telemetry unavailable', transform=ax.transAxes, ha='center')
    if history:
        fig, axes = plt.subplots(3, 2, figsize=(13, 11))
        panels = [([('reward', 'Mean reward'), ('reward_std', 'Within-group reward std')], 'Training reward and contrast', 'Reward'),
                  ([('loss', 'GRPO loss')], 'Loss (zero alone does not imply success)', 'Loss'),
                  ([('grad_norm', 'Gradient norm')], 'Policy update signal', 'Norm'),
                  ([('completions/clipped_ratio', 'Truncated fraction'), ('frac_reward_zero_std', 'Zero-variance group fraction')], 'Training health', 'Fraction'),
                  ([('completions/mean_length', 'Mean completion length')], 'Completion budget usage', 'Tokens'),
                  ([('kl', 'KL to reference')], 'KL regularization', 'KL')]
        for ax, (keys, title, ylabel) in zip(axes.flat, panels):
            lines(ax, history, keys, title, ylabel)
        axes[1, 1].set_ylim(-.02, 1.02)
        save(fig, 'training_diagnostics.png')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        lines(axes[0], history, [('learning_rate', 'Learning rate')], 'Learning rate schedule', 'Learning rate')
        lines(axes[1], history, [('rollout_format_valid_rate', 'Valid tagged output')],
              'Sampled training output quality', 'Fraction')
        axes[1].set_ylim(-.02, 1.02)
        save(fig, 'training_schedule_and_format.png')
        # DAPO-only figure. Dynamic sampling and Clip-Higher telemetry is absent on
        # GRPO runs, so nothing is drawn and nothing is implied for them.
        if any('dapo_resample_attempts' in r for r in history):
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
            lines(axes[0], history, [('frac_reward_zero_std', 'Before resampling'),
                                     ('dapo_post_filter_zero_std', 'After resampling')],
                  'Dynamic sampling: zero-variance groups', 'Fraction')
            axes[0].set_ylim(-.02, 1.02)
            lines(axes[1], history, [('dapo_resample_attempts', 'Generations per used group'),
                                     ('dapo_discarded_groups', 'Groups discarded in step')],
                  'Dynamic sampling cost', 'Count')
            lines(axes[2], history, [('clip_ratio/low_mean', 'Clipped low'),
                                     ('clip_ratio/high_mean', 'Clipped high (Clip-Higher region)')],
                  'Decoupled clipping activity', 'Token fraction')
            save(fig, 'dapo_diagnostics.png')
    if validation:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        lines(axes[0], validation, [(k, k.replace('_', ' ')) for k in
              ['balanced_accuracy', 'em_answerable', 'abstention_unanswerable']],
              'Fixed validation probe (not full validation)', 'Accuracy')
        axes[0].axhline(validation[0]['balanced_accuracy'], color=colors[0], linestyle='--',
                        label=f"Probe BA at step {validation[0]['step']}")
        axes[0].legend(fontsize=8)
        flattened = [dict(r, **r.get('path_shares', {})) for r in validation]
        lines(axes[1], flattened, [(k, k) for k in ['evidence', 'llm', 'invalid']], 'Probe routing', 'Fraction')
        lines(axes[2], validation, [('format_valid_rate', 'Format valid'), ('truncated_rate', 'Truncated')],
              'Probe output health', 'Fraction')
        for ax in axes:
            ax.set_ylim(-.02, 1.02)
        save(fig, 'validation_curves.png')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    keys = ['em_answerable', 'abstention_unanswerable', 'balanced_accuracy']
    x = np.arange(len(keys))
    for offset, (label, metrics, color) in enumerate(zip(['Baseline', 'After RL'], [bm, am], colors)):
        bars = axes[0].bar(x + (offset - .5) * .35, [metrics[k] for k in keys], .35, label=label, color=color)
        axes[0].bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
    axes[0].set_xticks(x, ['Answer EM', 'Fallback accuracy', 'Balanced accuracy'])
    axes[0].set(title=f'Full validation: n={len(paired)}', ylim=(0, 1.15), ylabel='Accuracy')
    axes[0].legend()
    bottoms = np.zeros(2)
    for key, color in zip(['evidence', 'llm', 'invalid'], ['#3569ad', '#3c956a', '#c65050']):
        vals = [m['path_shares'][key] for m in [bm, am]]
        axes[1].bar(['Baseline', 'After RL'], vals, bottom=bottoms, label=key, color=color)
        bottoms += vals
    axes[1].set(title='Full validation routing', ylim=(0, 1.15), ylabel='Fraction')
    axes[1].legend(fontsize=8)
    counts = [summary[k] for k in ['improved', 'regressed', 'unchanged']]
    bars = axes[2].bar(['Improved', 'Regressed', 'Unchanged'], counts, color=['#3c956a', '#c65050', '#999999'])
    axes[2].bar_label(bars)
    axes[2].set(title='Paired task success changes', ylabel='Examples', ylim=(0, max(counts) * 1.2 + 1))
    save(fig, 'baseline_comparison.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    paths = ['evidence', 'llm', 'invalid']
    for ax, label in zip(axes, [True, False]):
        matrix = np.zeros((3, 3), dtype=int)
        for row in paired:
            if row['is_answerable'] == label:
                matrix[paths.index(row['before_path']), paths.index(row['after_path'])] += 1
        ax.imshow(matrix, cmap='Blues', vmin=0)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        ax.set(xticks=range(3), yticks=range(3), xticklabels=paths, yticklabels=paths,
               xlabel='After RL path', ylabel='Baseline path',
               title='Answerable examples' if label else 'Unanswerable examples')
    save(fig, 'routing_transitions.png')
    if 'mean_rewards' in bm and 'mean_rewards' in am:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, name in zip(axes, ['r0', 'r1', 'r2']):
            bars = ax.bar(['Baseline', 'After RL'], [m['mean_rewards'][name] for m in [bm, am]], color=colors)
            ax.bar_label(bars, fmt='%.3f', padding=3)
            ax.set(title=f'{name.upper()} rescoring', ylabel='Mean reward')
            ax.margins(y=.25)
        fig.suptitle('Reward functions have different scales; compare before/after within each panel')
        save(fig, 'reward_comparison.png')
    delta = summary['balanced_accuracy_delta'] * 100
    low, high = [v * 100 for v in summary['paired_bootstrap_95_ci']]
    label = (f"{summary['reward'].upper()} + {summary['optimizer'].upper()}"
             if summary.get('optimizer') else 'RL')
    report = [f'# {label} impact report', '',
              f'Validation: {len(paired)} matched examples. Balanced accuracy change: **{delta:+.2f} percentage points**.',
              f'Paired, class-stratified bootstrap 95% interval: [{low:+.2f}, {high:+.2f}] points (2,000 draws, seed 0).',
              'This interval describes held-out example variability, not variability across training seeds. A degenerate interval does not establish population certainty.',
              '', f"Improved: {summary['improved']}; regressed: {summary['regressed']}; unchanged: {summary['unchanged']}; responses changed: {summary['changed_responses']}.", '',
              'EM is normalized exact match on answerable examples. Fallback accuracy requires the llm path on unanswerable examples.',
              'Task success changes use EM for answerable examples and correct fallback routing for unanswerable examples.',
              'Rising training reward alone does not establish better held-out task performance.', '']
    report.extend(f'- {warning}' for warning in warnings)
    report += ['', '## Figures', ''] + [f'![{name}]({name})' for name in figures]
    report += ['', '## Example improvements and regressions', '']
    for row in sorted(paired, key=lambda r: -abs(r['delta']))[:8]:
        report += [f"- {row['sample_id']} (success change {row['delta']:+.0f}): "
                   f"{row['before_path']} / {row['before_answer']!r} → {row['after_path']} / {row['after_answer']!r}"]
    (output / 'report.md').write_text('\n'.join(report) + '\n')
    event('analysis complete', output=output, figures=figures, warnings=warnings, **summary)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', required=True, type=Path)
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    analyze(args.baseline, args.run, args.output or args.run / 'analysis')
