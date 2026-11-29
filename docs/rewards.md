# Reward design reference

The code is authoritative; this file explains intent and the choices behind it.
Each reward is a pure function plus a frozen config dataclass, returning
`(reward, parts)` so every component is inspectable per sample.

| Reward | Module | Config | Idea |
|---|---|---|---|
| R0 | `src/rewards/r0_grace.py` | `R0Config` | GRACE baseline — reproduce before changing anything |
| R1 | `src/rewards/r1_cost_sensitive.py` | `R1Config` | Cost-sensitive: penalise retrieval the answer did not need |
| R2 | `src/rewards/r2_hard_gated.py` | `R2Config` | Hard-gated: no credit unless a gate condition holds |
| — | `src/rewards/overlong.py` | | DAPO soft length penalty. **Off by default** |
| — | `src/rewards/audit.py` | | Reward-hacking detectors, written to `audit.json` |
| — | `src/rewards/metrics.py` | | EM / TNR / balanced accuracy |

## To fill in per reward

For each of R0, R1, R2, write up:

1. **Formula** — the components and their weights, matching the dataclass defaults.
2. **Why these defaults** — what each weight is buying, and what you traded away.
3. **Failure mode it targets** — the specific behaviour this reward is meant to suppress.
4. **Failure mode it introduces** — every reward is gameable; name how.
5. **Audit that catches the gaming** — which detector in `audit.py`, and what threshold.

> Defaults live in the dataclasses, not here. `tests/test_r1.py` builds
> `R1Config()` with no arguments on purpose, so if you change a default the
> tests tell you. Quote defaults in prose only alongside the field name, and
> re-check them when you edit this file.

## Extending a reward

Mimic the existing pattern rather than inventing a new shape: frozen config
dataclass, pure function, `(reward, parts)` return. `parts` is what makes a
reward debuggable after the fact — a scalar alone cannot tell you *why* a run
collapsed. Add tests next to `tests/test_r1.py`.
