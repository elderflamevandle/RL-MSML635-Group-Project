# Team — task ownership (Task 0.1)

MSML635 Group 5. Fill this in before the first working session; an unowned task
is a task nobody does.

## Members

| # | Name | GitHub | Owns | Has GPU access? |
|---|---|---|---|---|
| 1 | _(name)_ | `@_____` | _(area)_ | _(Colab Pro / local CUDA / no)_ |
| 2 | _(name)_ | `@_____` | _(area)_ | |
| 3 | _(name)_ | `@_____` | _(area)_ | |

## Task assignment

Task numbers refer to the critical path in the root `README.md`.

| Task | What | Owner | Status |
|---|---|---|---|
| 0.1 | Fill this file; everyone clones and runs the test suite | | |
| 1.1 | Walking skeleton — get one verl step to run end to end | | |
| 2.1 | Full retrieval build (BM25 + dense, balanced split) | | |
| 2.3 | First R0 + GRPO run — **Week 2 gate** | | |
| 3.1 | Groq judge validation against 50 hand-labelled samples | | |
| 4.1 | Grid runs (R0/R1/R2 x GRPO/DAPO) | | |
| 4.3 | Reward-hacking audits | | |
| 5.4 | Report assembly | | |

## Working agreements

- **Branches, not direct pushes to `main`.** `git switch -c <name>/<topic>`, open a PR, let CI run.
- **Dependency changes go through uv.** `uv add <pkg>` then commit `uv.lock` with `pyproject.toml`. Never hand-edit the lock.
- **On a `uv.lock` merge conflict:** take either side, then re-run `uv lock`. Do not merge it by hand.
- **Run outputs do not go in git.** `results/` is ignored; share run directories via Drive.
- **Update `docs/STATUS.md`** at the end of your session.
