"""DAPO optimizer support for the single-GPU Colab path.

DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization) keeps GRPO's
group-relative advantage and changes five things around it. Four are expressible
as TRL ``GRPOConfig`` settings; dynamic sampling needs the trainer subclass here.

==========================  ==========================================================
DAPO component              How it is realized
==========================  ==========================================================
1. Clip-Higher              ``epsilon`` / ``epsilon_high`` (decoupled clip bounds)
2. Token-level PG loss      ``loss_type='bnpo'`` — sum over tokens / token count,
                            instead of GRPO's per-sequence mean then batch mean
3. No KL penalty            ``beta=0.0``
4. Overlong filtering       ``mask_truncated_completions=True`` — a completion that
                            never emitted EOS contributes no gradient
5. Dynamic sampling         ``DAPOTrainer`` below: a sampled group whose rewards have
                            zero within-group variance yields a zero advantage for
                            every member, so it contributes nothing to the update.
                            Such a group is discarded and another prompt is drawn.
==========================  ==========================================================

The paper's soft overlong punishment is a *reward* change, so it lives in
``src/rewards/overlong.py`` and is off by default: R0 must stay R0 for the
GRPO-vs-DAPO comparison to isolate the optimizer.

Dynamic sampling in the paper filters groups by binary accuracy 0 or 1. R0/R1/R2
return continuous values, so the criterion used here is TRL's own
``frac_reward_zero_std`` (zero within-group reward standard deviation), which
reduces to the paper's rule when rewards are binary.

No ML import at module scope: the pure helpers below are unit-testable, and
``dapo_trainer_class()`` imports TRL only when a DAPO run is actually started.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev

# Keys added by the DAPO work. A run_config.json written before these existed can
# still be resumed, provided the new value is the behaviour-preserving default.
LEGACY_COMPATIBLE_DEFAULTS = {
    'optimizer': 'grpo',
    'clip_ratio_low': 0.2,
    'clip_ratio_high': 0.28,
    'dynamic_sampling': True,
    'max_resample_attempts': 4,
    'max_zero_std_fraction': 0.0,
    'overlong_filtering': True,
    'token_level_loss': True,
    'dapo_kl_coef': 0.0,
    'overlong_buffer_tokens': 0,
    'overlong_penalty': 1.0,
}


@dataclass(frozen=True)
class DAPOSettings:
    """DAPO hyper-parameters. Defaults follow configs/r0_dapo.yaml."""

    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.28
    dynamic_sampling: bool = True
    # Replacement prompts drawn for one zero-variance group before giving up.
    # Each attempt costs one extra generation of num_generations completions.
    max_resample_attempts: int = 4
    # Largest tolerated fraction of zero-variance groups in a generation batch.
    max_zero_std_fraction: float = 0.0
    overlong_filtering: bool = True
    token_level_loss: bool = True
    kl_coef: float = 0.0
    # Soft overlong punishment; 0 disables it and leaves the reward untouched.
    overlong_buffer_tokens: int = 0
    overlong_penalty: float = 1.0

    def __post_init__(self):
        if not 0 < self.clip_ratio_low < 1:
            raise ValueError('clip_ratio_low must lie in (0, 1)')
        if self.clip_ratio_high < self.clip_ratio_low:
            raise ValueError('DAPO raises the upper clip bound; clip_ratio_high < clip_ratio_low')
        if self.max_resample_attempts < 0:
            raise ValueError('max_resample_attempts cannot be negative')
        if not 0 <= self.max_zero_std_fraction <= 1:
            raise ValueError('max_zero_std_fraction must lie in [0, 1]')
        if self.kl_coef < 0:
            raise ValueError('kl_coef cannot be negative')
        if self.overlong_buffer_tokens < 0 or self.overlong_penalty < 0:
            raise ValueError('Overlong buffer and penalty cannot be negative')

    @property
    def clip_higher(self) -> bool:
        return self.clip_ratio_high > self.clip_ratio_low

    @property
    def changes_reward(self) -> bool:
        """True when soft overlong punishment is on, so rewards are no longer pure R0/R1/R2."""
        return self.overlong_buffer_tokens > 0 and self.overlong_penalty > 0


def optimizer_overrides(optimizer: str, settings: DAPOSettings | None = None,
                        grpo_kl_coef: float = 0.001) -> dict:
    """TRL GRPOConfig fields that distinguish the two optimizers.

    ``grpo`` reproduces the existing baseline exactly: per-sequence loss, symmetric
    clip at 0.2, KL from ``--beta``, no truncation masking.
    """
    if optimizer == 'grpo':
        return {'loss_type': 'grpo', 'beta': grpo_kl_coef, 'epsilon': 0.2,
                'epsilon_high': None, 'mask_truncated_completions': False}
    if optimizer != 'dapo':
        raise ValueError(f'Unknown optimizer {optimizer!r}; expected grpo or dapo')
    settings = settings or DAPOSettings()
    return {'loss_type': 'bnpo' if settings.token_level_loss else 'grpo',
            'beta': settings.kl_coef,
            'epsilon': settings.clip_ratio_low,
            'epsilon_high': settings.clip_ratio_high,
            'mask_truncated_completions': settings.overlong_filtering}


def group_stds(values, group_size):
    """Population standard deviation of each consecutive group of rewards."""
    if group_size < 2:
        raise ValueError('A group-relative optimizer needs at least two responses per prompt')
    groups = [values[i:i + group_size] for i in range(0, len(values), group_size)]
    if not groups or any(len(g) != group_size for g in groups):
        raise ValueError('Expected complete rollout groups')
    return [pstdev(g) for g in groups]


def zero_std_fraction(values, group_size, tolerance=1e-12):
    """Fraction of groups that cannot contribute gradient signal."""
    stds = group_stds(values, group_size)
    return mean(s <= tolerance for s in stds)


def keep_generation_batch(zero_fraction, settings: DAPOSettings) -> bool:
    """DAPO's dynamic-sampling accept test for one generated batch."""
    return zero_fraction <= settings.max_zero_std_fraction


def summarize_sampling(records) -> dict:
    """Aggregate per-call dynamic-sampling records into run-level counts."""
    records = list(records)
    if not records:
        return {'generation_batches': 0, 'generated_groups': 0, 'discarded_groups': 0,
                'kept_without_resampling': 0, 'exhausted_attempts': 0,
                'extra_generation_fraction': 0.0}
    attempts = [r['attempts'] for r in records]
    return {'generation_batches': len(records),
            'generated_groups': sum(attempts),
            'discarded_groups': sum(a - 1 for a in attempts),
            'kept_without_resampling': sum(a == 1 for a in attempts),
            'exhausted_attempts': sum(not r['accepted'] for r in records),
            'extra_generation_fraction': sum(a - 1 for a in attempts) / sum(attempts)}


def dynamic_sampling_loop(initial, generate, measure, replace, settings: DAPOSettings,
                          describe=None, rollback=None) -> tuple[object, dict]:
    """Generate until a batch carries gradient signal, or attempts run out.

    Pure control flow, so it is testable without a GPU or TRL:

    ``initial``              the candidate batch the dataloader supplied
    ``generate(candidate)``  produce scored rollouts for one candidate batch
    ``measure()``            zero-variance group fraction of the batch just generated
    ``replace()``            draw a fresh candidate batch
    ``describe(candidate)``  optional label for the journal (e.g. sample ids)
    ``rollback()``           optional undo of logging side effects of a discarded batch

    Returns the accepted batch (or the last one, when attempts are exhausted) and a
    record of what it cost. Exhaustion is recorded rather than raised: a kept
    zero-variance group simply contributes no gradient, which the existing
    zero-gradient watchdog already reports.
    """
    label = describe or (lambda candidate: None)
    candidate, attempts, discarded = initial, 0, []
    while True:
        batch = generate(candidate)
        attempts += 1
        zero_fraction = measure()
        accepted = keep_generation_batch(zero_fraction, settings)
        if accepted or attempts > settings.max_resample_attempts:
            break
        discarded.append({'candidate': label(candidate),
                          'frac_reward_zero_std': zero_fraction})
        if rollback is not None:
            rollback()
        candidate = replace()
    record = {'attempts': attempts, 'accepted': bool(accepted),
              'frac_reward_zero_std': zero_fraction,
              'kept_candidate': label(candidate), 'discarded': discarded}
    return batch, record


def dapo_trainer_class():
    """Build the DAPOTrainer class. Imports TRL, so call it only for a DAPO run."""
    from trl import GRPOTrainer

    class DAPOTrainer(GRPOTrainer):
        """GRPOTrainer plus DAPO dynamic sampling.

        Clip-Higher, the token-level loss, KL removal and overlong filtering are
        already handled by the GRPOConfig built from :func:`optimizer_overrides`.
        Only dynamic sampling needs behaviour the base trainer does not provide.

        This project configures ``generation_batch_size == num_generations``, so each
        ``_generate_and_score_completions`` call produces exactly one prompt group.
        The accept test is written for the general multi-group case anyway.
        """

        def __init__(self, *args, dapo_settings=None, dapo_rows=None, dapo_journal=None,
                     dapo_seed=0, dapo_observer=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.dapo = dapo_settings or DAPOSettings()
            self._dapo_rows = list(dapo_rows or [])
            self._dapo_journal = Path(dapo_journal) if dapo_journal else None
            self._dapo_rng = random.Random(dapo_seed)
            self._dapo_observer = dapo_observer
            self.dapo_records: list[dict] = []
            if self.dapo.dynamic_sampling and len(self._dapo_rows) < 2:
                raise ValueError('Dynamic sampling needs the training rows to draw replacements from')

        # -- replacement prompts ------------------------------------------------
        def _dapo_replacement(self, size, exclude=()):
            """A fresh prompt, repeated to fill one generation batch.

            TRL's RepeatSampler hands ``_generate_and_score_completions`` the same
            prompt ``num_generations`` times, so a replacement keeps that shape.
            Prompts already found degenerate in this loop are skipped; redrawing one
            would most likely spend another generation on the same zero-variance group.
            """
            exclude = set(exclude)
            pool = [row for row in self._dapo_rows if self._dapo_ids([row])[0] not in exclude]
            pool = pool or self._dapo_rows        # every prompt tried: fall back to all
            row = pool[self._dapo_rng.randrange(len(pool))]
            return [dict(row) for _ in range(size)]

        @staticmethod
        def _dapo_ids(inputs):
            ids = []
            for row in inputs:
                raw = row.get('sample_json')
                try:
                    ids.append(json.loads(raw)['sample_id'] if raw else None)
                except (TypeError, ValueError, KeyError):
                    ids.append(None)
            return sorted({i for i in ids if i is not None})

        def _generate_and_score_completions(self, inputs):
            if not (self.dapo.dynamic_sampling and self.model.training):
                return super()._generate_and_score_completions(inputs)

            mode = 'train'
            snapshot = {}
            tried: set[str] = set()

            def generate(candidate):
                # Snapshot so a discarded group never enters this step's logged means.
                snapshot.clear()
                snapshot.update({k: list(v) for k, v in self._metrics[mode].items()})
                tried.update(self._dapo_ids(candidate))
                return super(DAPOTrainer, self)._generate_and_score_completions(candidate)

            def rollback():
                self._metrics[mode].clear()
                self._metrics[mode].update(snapshot)
                # Tokens really were generated, so keep that counter truthful.
                self._metrics[mode]['num_tokens'] = [self.state.num_input_tokens_seen]

            batch, record = dynamic_sampling_loop(
                initial=inputs, generate=generate,
                measure=lambda: self._metrics[mode]['frac_reward_zero_std'][-1],
                replace=lambda: self._dapo_replacement(len(inputs), tried),
                settings=self.dapo, describe=self._dapo_ids, rollback=rollback)
            record['step'] = self.state.global_step
            self.dapo_records.append(record)
            if self._dapo_journal is not None:
                self._dapo_journal.parent.mkdir(parents=True, exist_ok=True)
                with self._dapo_journal.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(record, default=str) + '\n')
            if self._dapo_observer is not None:
                self._dapo_observer(record)
            return batch

        def dapo_summary(self) -> dict:
            return {**summarize_sampling(self.dapo_records), 'settings': asdict(self.dapo)}

    return DAPOTrainer
