# Walking skeleton run — <date>

Copy this file to `docs/log/<date>-skeleton-run.md` and fill it as you go.
The point of the skeleton is not a good result; it is one verl step that
completes. Expect failures and record them — verl's YAML field names drift
between commits, and the next person needs your fixes.

**Date:** 
**Who:** 
**Where:** _(Colab / GPU server / laptop)_
**Config:** `configs/skeleton.yaml`
**Commit:** `git rev-parse --short HEAD` -> 

## Environment

```
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Output:

```

```

## What failed, in order

| # | Error (one line) | Cause | Fix |
|---|---|---|---|
| 1 | | | |
| 2 | | | |

## Final working config

Paste the diff against `configs/skeleton.yaml`, not the whole file:

```diff

```

## Outcome

- Steps completed: 
- Wall clock: 
- `run_status.json` terminal state: 
- Run directory: `results/<run_id>/`

## For the next person

- 
