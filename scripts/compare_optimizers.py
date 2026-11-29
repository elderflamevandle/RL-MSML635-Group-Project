"""Compare a GRPO run and a DAPO run that share a baseline and validation split.

Both runs must have been evaluated already (``results/<run>/evaluation/metrics.json``),
which the Colab notebook does in its own step. Nothing is trained or generated here, so
this runs on a laptop.

The optimizer difference is only interpretable when everything else matches, so the
protocol fields recorded at evaluation time — validation split hash, prompt protocol,
token budgets, inference dtype — are compared and a mismatch is a hard error. Settings
that differ but are not fatal (step count, group size, seed, reward) are reported as
caveats instead of being silently averaged away.

Writes to the output directory:
    optimizer_comparison.json  — metrics, per-example paired deltas, caveats
    optimizer_comparison.md    — table and caveats, ready to paste into the report
    optimizer_comparison.csv   — the same table
    optimizer_comparison.png   — grouped bars, plus training-curve overlay when available
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.analyze_colab import paired_comparison, read_jsonl
from src.training.colab_support import event, write_json

# Equal in both runs or the optimizer difference is confounded.
PROTOCOL = ['split_sha256', 'prompt_protocol', 'max_prompt_length', 'max_new_tokens',
            'inference_dtype']
# Reported rather than enforced: a difference here is a caveat for the write-up.
SETTINGS = ['reward', 'steps', 'num_generations', 'gradient_accumulation_steps',
            'learning_rate', 'lora_rank', 'lora_alpha', 'temperature', 'seed',
            'train_sha256', 'unique_prompts_per_update']
METRICS = ['balanced_accuracy', 'em_answerable', 'abstention_unanswerable',
           'format_valid_rate', 'truncated_rate', 'mean_completion_tokens']


def load_run(run: Path) -> dict:
    run = Path(run)
    metrics_path = run / 'evaluation' / 'metrics.json'
    if not metrics_path.exists():
        raise FileNotFoundError(
            f'{metrics_path} is missing. Evaluate the adapter before comparing optimizers.')
    config_path = run / 'run_config.json'
    status_path = run / 'run_status.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    return {'path': run, 'name': run.name,
            'metrics': json.loads(metrics_path.read_text()),
            'predictions': read_jsonl(run / 'evaluation' / 'predictions.jsonl'),
            'config': config, 'status': status,
            'optimizer': status.get('optimizer') or config.get('optimizer') or 'unknown',
            'history': read_jsonl(run / 'training_metrics.jsonl')}


def check_protocol(runs, baseline_metrics):
    """Reject comparisons whose evaluations are not like-for-like."""
    for field in PROTOCOL:
        values = {run['name']: run['metrics'].get(field) for run in runs}
        values['baseline'] = baseline_metrics.get(field)
        present = {name: value for name, value in values.items() if value is not None}
        if len(set(present.values())) > 1:
            raise ValueError(f'Runs are not comparable: {field} differs ({present})')
        if len(present) < len(values):
            missing = sorted(set(values) - set(present))
            raise ValueError(f'{field} is missing from {missing}; protocol equivalence '
                             'cannot be verified, so no comparison is written')


def collect_caveats(runs):
    caveats = []
    for field in SETTINGS:
        values = {run['name']: run['config'].get(field) for run in runs}
        if len(set(map(repr, values.values()))) > 1:
            caveats.append(f'{field} differs between runs: {values}. The measured gap is '
                           'not attributable to the optimizer alone.')
    for run in runs:
        status = run['status'].get('status')
        if status and status != 'complete':
            caveats.append(f"{run['name']} ended with status {status!r}; its result reflects "
                           'a halted run.')
        if run['config'].get('reward_is_unmodified') is False:
            caveats.append(f"{run['name']} applied soft overlong punishment, so its reward is "
                           'not the plain reward function. The comparison mixes optimizer and '
                           'reward changes.')
        dapo = run['status'].get('dapo') or {}
        if dapo.get('extra_generation_fraction'):
            caveats.append(
                f"{run['name']} spent {dapo['extra_generation_fraction']:.0%} of its generation on "
                f"groups dynamic sampling discarded ({dapo['discarded_groups']} of "
                f"{dapo['generated_groups']}). Equal step counts are not equal compute.")
        if dapo.get('exhausted_attempts'):
            caveats.append(
                f"{run['name']} kept {dapo['exhausted_attempts']} zero-variance groups after "
                'exhausting its resample budget; those contributed no gradient.')
    if len({run['optimizer'] for run in runs}) < len(runs):
        caveats.append('Two runs report the same optimizer; check the directories passed in.')
    caveats.append('One seed per optimizer. Differences of a few points are within the range '
                   'single-seed RL runs vary by, and no seed-variance estimate is available here.')
    return caveats


def compare(baseline: Path, runs, output: Path, bootstrap=2000, seed=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    baseline, output = Path(baseline), Path(output)
    baseline_metrics = json.loads((baseline / 'metrics.json').read_text())
    baseline_predictions = read_jsonl(baseline / 'predictions.jsonl')
    runs = [load_run(run) for run in runs]
    check_protocol(runs, baseline_metrics)
    output.mkdir(parents=True, exist_ok=True)

    for run in runs:
        rows, summary = paired_comparison(baseline_predictions, run['predictions'],
                                          seed=seed, bootstrap=bootstrap)
        run['paired'] = {row['sample_id']: row for row in rows}
        run['summary'] = summary

    # Head-to-head on the examples both runs were scored on, paired per example.
    head_to_head = None
    if len(runs) == 2:
        first, second = runs
        shared = sorted(set(first['paired']) & set(second['paired']))
        answerable = {sid: first['paired'][sid]['is_answerable'] for sid in shared}
        deltas = {sid: second['paired'][sid]['after_score'] - first['paired'][sid]['after_score']
                  for sid in shared}
        groups = [np.array([deltas[s] for s in shared if answerable[s] == label])
                  for label in (True, False)]
        if all(len(g) for g in groups):
            rng = np.random.default_rng(seed)
            draws = sum(rng.choice(g, size=(bootstrap, len(g)), replace=True).mean(axis=1)
                        for g in groups) / 2
            head_to_head = {
                'direction': f"{second['optimizer']} minus {first['optimizer']}",
                'n': len(shared),
                'balanced_accuracy_delta': float(sum(g.mean() for g in groups) / 2),
                'paired_bootstrap_95_ci': [float(x) for x in np.quantile(draws, [0.025, 0.975])],
                'better_on': sum(v > 0 for v in deltas.values()),
                'worse_on': sum(v < 0 for v in deltas.values()),
                'tied_on': sum(v == 0 for v in deltas.values()),
                'bootstrap_draws': bootstrap, 'seed': seed}

    caveats = collect_caveats(runs)
    table = [{'run': 'baseline (no RL)', 'optimizer': 'none',
              **{m: baseline_metrics.get(m) for m in METRICS}, 'balanced_accuracy_delta': 0.0}]
    for run in runs:
        table.append({'run': run['name'], 'optimizer': run['optimizer'],
                      **{m: run['metrics'].get(m) for m in METRICS},
                      'balanced_accuracy_delta': run['summary']['balanced_accuracy_delta']})

    result = {'baseline': str(baseline), 'metric_table': table,
              'per_run': {run['name']: {'optimizer': run['optimizer'],
                                        'vs_baseline': run['summary'],
                                        'dapo_sampling': {k: v for k, v in
                                                          (run['status'].get('dapo') or {}).items()
                                                          if k != 'settings'} or None}
                          for run in runs},
              'head_to_head': head_to_head, 'caveats': caveats,
              'protocol_verified_fields': PROTOCOL}
    write_json(output / 'optimizer_comparison.json', result)

    columns = ['run', 'optimizer', *METRICS, 'balanced_accuracy_delta']
    with (output / 'optimizer_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(table)

    def cell(value):
        return f'{value:.3f}' if isinstance(value, float) else ('' if value is None else str(value))

    lines = ['# Optimizer comparison: GRPO vs DAPO', '',
             f'Baseline: `{baseline}`. Same validation split and decoding protocol for every row '
             f'(verified on {", ".join(PROTOCOL)}).', '',
             '| ' + ' | '.join(columns) + ' |',
             '|' + '|'.join(['---'] * len(columns)) + '|']
    lines += ['| ' + ' | '.join(cell(row.get(c)) for c in columns) + ' |' for row in table]
    if head_to_head:
        low, high = [v * 100 for v in head_to_head['paired_bootstrap_95_ci']]
        lines += ['', '## Head to head', '',
                  f"{head_to_head['direction']}: **{head_to_head['balanced_accuracy_delta'] * 100:+.2f} "
                  f'percentage points** of balanced accuracy on {head_to_head["n"]} paired examples.',
                  f'Paired, class-stratified bootstrap 95% interval: [{low:+.2f}, {high:+.2f}] points.',
                  f"Better on {head_to_head['better_on']} examples, worse on "
                  f"{head_to_head['worse_on']}, tied on {head_to_head['tied_on']}.",
                  '', 'This interval describes validation-example variability only. It says nothing '
                  'about how much either optimizer would move across training seeds.']
    lines += ['', '## Caveats', ''] + [f'- {c}' for c in caveats]
    lines += ['', '## Figure', '', '![comparison](optimizer_comparison.png)']
    (output / 'optimizer_comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    keys = ['balanced_accuracy', 'em_answerable', 'abstention_unanswerable', 'format_valid_rate']
    labels = ['Balanced accuracy', 'Answer EM', 'Fallback accuracy', 'Valid format']
    series = [('Baseline', baseline_metrics)] + [
        (f"{run['optimizer'].upper()}", run['metrics']) for run in runs]
    width = 0.8 / len(series)
    has_curves = any(run['history'] for run in runs)
    fig, axes = plt.subplots(1, 2 if has_curves else 1,
                             figsize=(14 if has_curves else 8, 4.6), squeeze=False)
    ax = axes[0][0]
    x = np.arange(len(keys))
    for i, (label, metrics) in enumerate(series):
        values = [metrics.get(k) or 0 for k in keys]
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, label=label)
        ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set(title='Full validation after RL', ylim=(0, 1.18), ylabel='Score')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.2)
    if has_curves:
        ax = axes[0][1]
        for run in runs:
            points = [(r['step'], r['reward']) for r in run['history']
                      if isinstance(r.get('reward'), (int, float))]
            if points:
                ax.plot(*zip(*points), label=f"{run['optimizer'].upper()} mean reward")
        ax.set(title='Training reward by optimizer', xlabel='Optimizer step', ylabel='Mean reward')
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, 'Telemetry unavailable', transform=ax.transAxes, ha='center')
    fig.tight_layout()
    fig.savefig(output / 'optimizer_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    event('optimizer comparison complete', output=output,
          runs={run['name']: run['optimizer'] for run in runs},
          head_to_head=head_to_head, caveats=len(caveats))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--baseline', required=True, type=Path,
                    help='Baseline evaluation directory (metrics.json + predictions.jsonl)')
    ap.add_argument('--run', action='append', required=True, type=Path, dest='runs',
                    help='Training run directory; pass twice (GRPO first, then DAPO)')
    ap.add_argument('--output', type=Path, default=Path('results/optimizer_comparison'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if len(args.runs) < 2:
        ap.error('Pass --run twice to compare two optimizers')
    compare(args.baseline, args.runs, args.output, seed=args.seed)


if __name__ == '__main__':
    main()
