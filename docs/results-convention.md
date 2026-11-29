# Results convention

Every run writes exactly one directory: `results/<run_id>/`.

`run_id` is produced by `src/training/run_naming.py` as:

```
<reward>_<optimizer>_<model>_s<seed>_<timestamp>
```

e.g. `r0_grpo_qwen2.5-3b_s0_20261129-2104`. The seed and timestamp are part of
the name so two runs of the same configuration never collide, and so a run can
be traced back to its config without opening it.

## Contents

| File | Written by | What it holds |
|---|---|---|
| `config.yaml` | launcher | Exact config used, copied at launch — not a reference to `configs/`, a copy, so later edits to `configs/` don't rewrite history |
| `train.log` | trainer | Raw stdout/stderr of the run |
| `training_metrics.jsonl` | trainer | One JSON object per step (reward parts, DAPO columns where applicable) |
| `metrics.json` | `src/eval/evaluate.py` | Final aggregate metrics (EM, TNR, balanced) |
| `predictions.jsonl` | `src/eval/evaluate.py` | One line per eval sample: prompt, response, parsed fields, reward |
| `audit.json` | `scripts/run_audits.py` | Reward-hacking audit results |
| `run_status.json` | trainer | Terminal state, step count, optimizer used |
| `analysis/` | `scripts/analyze_colab.py`, `plot_*.py` | Per-run plots |

## Rules

1. **`results/` is git-ignored.** Run outputs belong in Drive or an artifact
   store, not in git history — they are large and regenerable.
2. **Never edit a run directory after the fact.** If a run is wrong, re-run it.
   An edited `metrics.json` with no matching `train.log` is unfalsifiable.
3. **Comparisons read from `results/`, never from notebooks.**
   `scripts/make_comparison_table.py` and `scripts/compare_optimizers.py` take
   `--results-dir` and refuse to compare runs whose protocols differ.
