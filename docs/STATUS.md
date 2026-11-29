# STATUS

> Update this at the end of every working session. It is the first thing a
> teammate (or you, in two weeks) reads. Keep it short and keep it true:
> a stale STATUS is worse than none.

**Last updated:** 2026-11-29
**Updated by:** _(name)_

## Done

- Repo published: https://github.com/elderflamevandle/RL-MSML635-Group-Project (public, MIT)
- Reproducible environment: `uv.lock` + `.python-version`, one `uv sync --frozen --extra dev` on Windows/macOS/Linux
- Test suite: 159 passed, 1 skipped, 1 slow deselected
- CI: GitHub Actions rebuilds the env from the lock on Ubuntu + Windows
- _(add: rewards implemented, retrieval built, runs completed...)_

## In progress

- _(task — owner — expected finish)_

## Blocked / needs a decision

- _(what is blocked, on what, and who can unblock it)_

## Next session

1. _(the single next action, concrete enough to start cold)_

## Where things run

| Thing | Where | Notes |
|---|---|---|
| Tests, linting, sanity checks | any laptop | `uv run pytest -q -m "not slow"` |
| Full retrieval build | laptop or Colab | dense retriever downloads a model once |
| Training runs | Colab (notebooks/) or GPU server | server path needs verl; see root README |
| Report + figures | any laptop | reads `results/`, writes `docs/figures/` |
