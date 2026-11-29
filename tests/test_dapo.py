"""DAPO optimizer settings, dynamic-sampling filter and overlong shaping."""
import json
from dataclasses import asdict

import pytest

from scripts.train_colab import build_parser, make_reward
from src.common.types import Sample
from src.rewards.overlong import completion_lengths, soft_overlong_penalty
from src.training.dapo import (
    dynamic_sampling_loop,
    DAPOSettings, LEGACY_COMPATIBLE_DEFAULTS, group_stds, keep_generation_batch,
    optimizer_overrides, summarize_sampling, zero_std_fraction,
)


def sample(i, answerable=True):
    return Sample(str(i), 'Where is Paris?', ['Paris is in France.'], ['The sea is blue.'],
                  'France', ['Paris is in France.'],
                  ['Paris is in France.'] if answerable else ['The sea is blue.'], answerable)


# --- optimizer settings -------------------------------------------------------

def test_grpo_overrides_reproduce_the_existing_baseline():
    overrides = optimizer_overrides('grpo', grpo_kl_coef=0.001)
    assert overrides == {'loss_type': 'grpo', 'beta': 0.001, 'epsilon': 0.2,
                         'epsilon_high': None, 'mask_truncated_completions': False}


def test_dapo_overrides_apply_clip_higher_token_loss_no_kl_and_filtering():
    overrides = optimizer_overrides('dapo', DAPOSettings(), grpo_kl_coef=0.001)
    assert overrides['epsilon'] == 0.2 and overrides['epsilon_high'] == 0.28
    assert overrides['loss_type'] == 'bnpo'          # token-level normalization
    assert overrides['beta'] == 0.0                  # KL removed, ignoring --beta
    assert overrides['mask_truncated_completions'] is True
    assert DAPOSettings().clip_higher


def test_dapo_components_are_individually_disableable():
    settings = DAPOSettings(token_level_loss=False, overlong_filtering=False, kl_coef=0.01,
                            clip_ratio_high=0.2)
    overrides = optimizer_overrides('dapo', settings)
    assert overrides == {'loss_type': 'grpo', 'beta': 0.01, 'epsilon': 0.2,
                         'epsilon_high': 0.2, 'mask_truncated_completions': False}
    assert not settings.clip_higher


def test_unknown_optimizer_and_invalid_clip_bounds_are_rejected():
    with pytest.raises(ValueError):
        optimizer_overrides('ppo')
    with pytest.raises(ValueError):          # DAPO raises the ceiling, never lowers it
        DAPOSettings(clip_ratio_low=0.3, clip_ratio_high=0.2)
    with pytest.raises(ValueError):
        DAPOSettings(clip_ratio_low=0.0)
    with pytest.raises(ValueError):
        DAPOSettings(max_zero_std_fraction=1.5)
    with pytest.raises(ValueError):
        DAPOSettings(kl_coef=-1)


# --- dynamic sampling ---------------------------------------------------------

def test_zero_variance_groups_are_identified_per_group_not_across_the_batch():
    # Two groups of two. Rewards differ between groups but not inside either, so
    # neither can produce a gradient: group-relative advantages are all zero.
    assert zero_std_fraction([1.0, 1.0, 0.0, 0.0], 2) == 1.0
    assert zero_std_fraction([1.0, 0.5, 0.0, 0.0], 2) == 0.5
    assert zero_std_fraction([1.0, 0.5, 0.0, 0.25], 2) == 0.0
    assert group_stds([1.0, 1.0], 2) == [0.0]


def test_group_shape_is_enforced():
    with pytest.raises(ValueError):
        zero_std_fraction([1.0, 0.5, 0.0], 2)       # incomplete trailing group
    with pytest.raises(ValueError):
        zero_std_fraction([1.0, 0.5], 1)            # a group of one has no contrast


def test_default_filter_rejects_any_zero_variance_group():
    strict = DAPOSettings()
    assert keep_generation_batch(0.0, strict)
    assert not keep_generation_batch(0.25, strict)
    tolerant = DAPOSettings(max_zero_std_fraction=0.5)
    assert keep_generation_batch(0.5, tolerant)
    assert not keep_generation_batch(0.75, tolerant)


def test_sampling_summary_reports_the_extra_generation_cost():
    records = [{'attempts': 1, 'accepted': True}, {'attempts': 3, 'accepted': True},
               {'attempts': 5, 'accepted': False}]
    summary = summarize_sampling(records)
    assert summary['generation_batches'] == 3
    assert summary['generated_groups'] == 9          # 1 + 3 + 5
    assert summary['discarded_groups'] == 6
    assert summary['kept_without_resampling'] == 1
    assert summary['exhausted_attempts'] == 1        # kept a zero-variance group
    assert summary['extra_generation_fraction'] == pytest.approx(6 / 9)
    assert summarize_sampling([])['generated_groups'] == 0


# --- overlong handling --------------------------------------------------------

def test_soft_overlong_punishment_is_zero_inside_the_budget_and_saturates_at_minus_one():
    penalty = lambda length: soft_overlong_penalty(length, 512, buffer_tokens=64)
    assert penalty(100) == 0.0
    assert penalty(448) == 0.0                       # 512 - 64, still unpenalized
    assert penalty(480) == pytest.approx(-0.5)       # halfway into the buffer
    assert penalty(512) == -1.0
    assert penalty(600) == -1.0                      # saturated, never below -1
    assert soft_overlong_penalty(600, 512) == 0.0    # buffer 0 disables it entirely


def test_overlong_punishment_validates_its_arguments():
    with pytest.raises(ValueError):
        soft_overlong_penalty(10, 512, buffer_tokens=600)
    with pytest.raises(ValueError):
        soft_overlong_penalty(-1, 512, buffer_tokens=64)


def test_completion_lengths_prefer_trl_ids_over_retokenizing():
    assert completion_lengths(['a', 'bb'], [[1, 2, 3], [4]]) == [3, 1]
    with pytest.raises(ValueError):
        completion_lengths(['a', 'bb'], [[1]])
    with pytest.raises(ValueError):
        completion_lengths(['a'])                    # no ids and no tokenizer


def test_reward_is_untouched_by_default_and_shaped_only_on_request():
    text = '<evidence>Paris is in France.</evidence><answer>France</answer>'
    raw = [json.dumps(asdict(sample(1)))]
    plain = make_reward('r0')([text], raw, completion_ids=[[0] * 500])
    shaped = make_reward('r0', overlong=dict(max_completion_length=512, buffer_tokens=64,
                                             penalty=1.0))([text], raw, completion_ids=[[0] * 500])
    assert shaped[0] < plain[0]
    assert shaped[0] == pytest.approx(plain[0] - 52 / 64)


# --- CLI wiring ---------------------------------------------------------------

def test_cli_defaults_to_grpo_so_existing_commands_are_unchanged():
    args = build_parser().parse_args([])
    assert args.optimizer == 'grpo'
    assert optimizer_overrides(args.optimizer, grpo_kl_coef=args.beta)['beta'] == 0.001


def test_dapo_cli_defaults_match_the_server_config_and_keep_the_reward_pure():
    args = build_parser().parse_args(['--optimizer', 'dapo'])
    assert (args.clip_ratio_low, args.clip_ratio_high) == (0.2, 0.28)
    assert args.dynamic_sampling and args.overlong_filtering and args.token_level_loss
    assert args.dapo_kl_coef == 0.0
    assert args.overlong_buffer_tokens == 0          # reward stays exactly R0
    assert not DAPOSettings(overlong_buffer_tokens=args.overlong_buffer_tokens).changes_reward
    assert DAPOSettings(overlong_buffer_tokens=64).changes_reward


def test_legacy_defaults_cover_every_new_run_config_key():
    before = set(vars(build_parser().parse_args([])))
    new = {'optimizer', 'clip_ratio_low', 'clip_ratio_high', 'dynamic_sampling',
           'max_resample_attempts', 'max_zero_std_fraction', 'overlong_filtering',
           'token_level_loss', 'dapo_kl_coef', 'overlong_buffer_tokens', 'overlong_penalty'}
    assert new <= before
    # Every added key needs a resume-compatible default, or resuming a pre-DAPO
    # checkpoint would fail the run_config equality check.
    assert new == set(LEGACY_COMPATIBLE_DEFAULTS)
    args = build_parser().parse_args([])
    for key, value in LEGACY_COMPATIBLE_DEFAULTS.items():
        assert getattr(args, key) == value


# --- dynamic-sampling control flow -------------------------------------------

class FakeGeneration:
    """Scripted zero-variance fractions, so the resample loop is testable on CPU."""

    def __init__(self, fractions):
        self.fractions = list(fractions)
        self.generated, self.rolled_back, self.replacements = [], 0, 0
        self.last = None

    def generate(self, candidate):
        self.generated.append(candidate)
        self.last = self.fractions[len(self.generated) - 1]
        return f'batch-for-{candidate}'

    def measure(self):
        return self.last

    def replace(self):
        self.replacements += 1
        return f'fresh{self.replacements}'

    def rollback(self):
        self.rolled_back += 1


def run_loop(fractions, settings=None):
    fake = FakeGeneration(fractions)
    batch, record = dynamic_sampling_loop(
        initial='from-dataloader', generate=fake.generate, measure=fake.measure,
        replace=fake.replace, settings=settings or DAPOSettings(), describe=lambda c: c,
        rollback=fake.rollback)
    return fake, batch, record


def test_a_batch_with_signal_is_used_immediately_and_nothing_is_redrawn():
    fake, batch, record = run_loop([0.0])
    assert batch == 'batch-for-from-dataloader'
    assert (record['attempts'], record['accepted']) == (1, True)
    assert (fake.replacements, fake.rolled_back) == (0, 0)
    assert record['discarded'] == []


def test_zero_variance_batches_are_discarded_until_one_carries_signal():
    fake, batch, record = run_loop([1.0, 1.0, 0.0])
    assert batch == 'batch-for-fresh2'            # the accepted replacement is returned
    assert (record['attempts'], record['accepted']) == (3, True)
    assert record['kept_candidate'] == 'fresh2'
    assert [d['candidate'] for d in record['discarded']] == ['from-dataloader', 'fresh1']
    # Logged metrics are rolled back once per discarded batch, never for the kept one.
    assert fake.rolled_back == 2
    assert fake.generated == ['from-dataloader', 'fresh1', 'fresh2']


def test_exhausted_attempts_keep_the_last_batch_and_record_the_failure():
    # Four replacements allowed means five generations at most.
    fake, batch, record = run_loop([1.0] * 9)
    assert (record['attempts'], record['accepted']) == (5, False)
    assert len(fake.generated) == 5 and fake.rolled_back == 4
    assert batch == 'batch-for-fresh4'
    assert summarize_sampling([record])['exhausted_attempts'] == 1


def test_resampling_can_be_switched_off_entirely():
    fake, _, record = run_loop([1.0, 0.0], DAPOSettings(max_resample_attempts=0))
    assert (record['attempts'], record['accepted']) == (1, False)
    assert fake.replacements == 0                  # no redraw, zero-variance group kept


def test_partially_degenerate_batches_are_accepted_under_a_tolerance():
    fake, _, record = run_loop([0.5], DAPOSettings(max_zero_std_fraction=0.5))
    assert record['accepted'] and fake.replacements == 0
