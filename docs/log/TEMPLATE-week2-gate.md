# Week 2 gate — R0 + GRPO — <date>

Copy to `docs/log/<date>-week2-gate.md`. This is the go/no-go: a full-size R0
baseline under GRPO that reproduces the GRACE result closely enough to build on.
If it does not, nothing downstream is interpretable.

**Date:** 
**Who:** 
**Where:** 
**Config:** `configs/r0_grpo.yaml`
**Commit:** 
**Run id:** 

## Protocol actually used

| Knob | Planned | Actual | Why it differs |
|---|---|---|---|
| steps | | | |
| responses / prompt | | | |
| model | | | |
| seed | | | |
| train / val sizes | | | |

Any row where planned != actual is a comparability caveat. Record it here or the
grid runs in Week 4 cannot be compared against this one.

## Results

| Metric | Value | GRACE reference | Delta |
|---|---|---|---|
| EM | | | |
| TNR | | | |
| balanced | | | |
| mean reward (final 10 steps) | | — | — |

Reward curve: `results/<run_id>/analysis/`

## Audit

`uv run python scripts/run_audits.py --run results/<run_id>`

| Detector | Flagged | Notes |
|---|---|---|
| | | |

## Gate decision

- [ ] **PASS** — proceed to R1/R2 and the grid
- [ ] **FAIL** — diagnose first

Reasoning: 

## Open questions

- 
