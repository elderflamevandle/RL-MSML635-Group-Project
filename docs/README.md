# docs/ — index and status

The root `README.md` links into this folder in 16 places. This index says what
each file is for and whether it has been written yet, so a reader (or a grader)
can tell "not written" apart from "missing".

| File | Purpose | Status |
|---|---|---|
| `STATUS.md` | Live snapshot: what's done, what's left, what runs where. Read first. | skeleton — fill per session |
| `team.md` | Task 0.1: who owns which task. | skeleton — fill once |
| `rewards.md` | Reward design reference (R0/R1/R2 + overlong penalty). | skeleton — code is authoritative |
| `results-convention.md` | Layout of `results/<run_id>/`. | written |
| `log/` | One file per real run. Copy a `TEMPLATE-*.md` and fill it. | templates written |
| `report/` | Final write-up: `REPORT.md` + four section files. | skeletons — fill in Week 5 |
| `figures/` | Generated PNGs from `scripts/plot_*.py`. Git-ignored. | directory only |

## What is NOT in this folder

The root README's TL;DR points at two planning documents:

- `docs/superpowers/specs/2026-10-11-rl-rag-reward-design-plan.md`
- `docs/superpowers/plans/2026-10-11-rl-rag-reward-design.md`

These were never committed. They were produced by a local planning tool, not by
the project. Either copy them in (they are useful history) or drop those three
lines from the README — right now they are dead links in a public repo. Same for
`HANDOFF.md`, referenced once near the end of the root README.

## Why `figures/` is tracked but empty

`scripts/plot_rq1.py`, `plot_rq2.py` and `plot_path_shares.py` default to
`--out docs/figures/<name>.png` and call `savefig` **without** creating the
directory first. On a fresh clone that raised `FileNotFoundError`. The
`.gitkeep` file makes the directory exist for everyone; the PNGs themselves stay
git-ignored (`docs/figures/*.png` in `.gitignore`) because they are regenerable
run output.
