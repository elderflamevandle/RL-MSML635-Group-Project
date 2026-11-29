"""Guards on the GRPO vs DAPO comparison: refuse unlike evaluations, surface caveats."""
import json

import pytest

from scripts.compare_optimizers import check_protocol, collect_caveats, compare, load_run

PROTOCOL = dict(split_sha256='abc', prompt_protocol='chat_non_thinking_v1',
                max_prompt_length=2048, max_new_tokens=512, inference_dtype='torch.bfloat16')


def metrics(**overrides):
    return dict(PROTOCOL, balanced_accuracy=.5, em_answerable=.3,
                abstention_unanswerable=.7, format_valid_rate=1.0, truncated_rate=0.0,
                mean_completion_tokens=30.0, n=4, **overrides)


def prediction(i, answerable, path, em):
    return dict(sample_id=f's{i}', is_answerable=answerable, path=path, em=em,
                answer='France' if em else 'unknown', raw_response=f'{path}:{em}:{i}',
                question='q', gold_answer='France')


def write_eval(directory, scores, **overrides):
    """scores: (answerable, path, em) per example."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'metrics.json').write_text(json.dumps(metrics(**overrides)))
    rows = [prediction(i, *score) for i, score in enumerate(scores)]
    (directory / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def write_run(root, name, optimizer, scores, config=None, status=None):
    run = root / name
    write_eval(run / 'evaluation', scores, checkpoint=f'{name}/adapter')
    (run / 'run_config.json').write_text(json.dumps(dict(
        {'optimizer': optimizer, 'reward': 'r0', 'steps': 20, 'num_generations': 4,
         'gradient_accumulation_steps': 16, 'learning_rate': 1e-5, 'lora_rank': 16,
         'lora_alpha': 32, 'temperature': .9, 'seed': 0, 'train_sha256': 'deadbeef',
         'unique_prompts_per_update': 4, 'reward_is_unmodified': True}, **(config or {}))))
    (run / 'run_status.json').write_text(json.dumps(dict(
        {'status': 'complete', 'optimizer': optimizer, 'reward': 'r0'}, **(status or {}))))
    (run / 'training_metrics.jsonl').write_text(
        ''.join(json.dumps({'step': s, 'loss': 0.1, 'reward': 0.5 + s / 100}) + '\n'
                for s in (1, 2)))
    return run


BOTH_CLASSES = [(True, 'evidence', 1), (True, 'evidence', 0),
                (False, 'llm', 0), (False, 'evidence', 0)]


def test_evaluations_with_different_protocols_are_refused(tmp_path):
    a = write_run(tmp_path, 'grpo_run', 'grpo', BOTH_CLASSES)
    b = write_run(tmp_path, 'dapo_run', 'dapo', BOTH_CLASSES)
    # A different completion budget makes the two numbers incomparable.
    path = b / 'evaluation' / 'metrics.json'
    path.write_text(json.dumps(metrics(max_new_tokens=256)))
    with pytest.raises(ValueError, match='max_new_tokens differs'):
        check_protocol([load_run(a), load_run(b)], metrics())


def test_missing_protocol_metadata_blocks_the_comparison(tmp_path):
    a = write_run(tmp_path, 'grpo_run', 'grpo', BOTH_CLASSES)
    stripped = {k: v for k, v in metrics().items() if k != 'split_sha256'}
    (a / 'evaluation' / 'metrics.json').write_text(json.dumps(stripped))
    with pytest.raises(ValueError, match='split_sha256 is missing'):
        check_protocol([load_run(a)], metrics())


def test_differing_training_settings_become_caveats_not_silent_averaging(tmp_path):
    a = write_run(tmp_path, 'grpo_run', 'grpo', BOTH_CLASSES)
    b = write_run(tmp_path, 'dapo_run', 'dapo', BOTH_CLASSES, config={'steps': 75, 'seed': 1})
    caveats = ' '.join(collect_caveats([load_run(a), load_run(b)]))
    assert 'steps differs' in caveats and 'seed differs' in caveats
    assert 'One seed per optimizer' in caveats


def test_dynamic_sampling_cost_and_halted_runs_are_reported(tmp_path):
    run = write_run(tmp_path, 'dapo_run', 'dapo', BOTH_CLASSES,
                    config={'reward_is_unmodified': False},
                    status={'status': 'stopped_zero_gradient',
                            'dapo': {'generated_groups': 30, 'discarded_groups': 12,
                                     'extra_generation_fraction': 0.4,
                                     'exhausted_attempts': 3, 'generation_batches': 20}})
    caveats = ' '.join(collect_caveats([load_run(run)]))
    assert 'stopped_zero_gradient' in caveats
    assert '40% of its generation' in caveats and '12 of 30' in caveats
    assert 'kept 3 zero-variance groups' in caveats
    assert 'soft overlong punishment' in caveats       # reward was not plain R0


def test_unevaluated_run_is_named_rather_than_silently_skipped(tmp_path):
    run = write_run(tmp_path, 'dapo_run', 'dapo', BOTH_CLASSES)
    (run / 'evaluation' / 'metrics.json').unlink()
    with pytest.raises(FileNotFoundError, match='Evaluate the adapter'):
        load_run(run)


def test_head_to_head_pairs_examples_and_writes_every_artifact(tmp_path):
    baseline = tmp_path / 'baseline'
    write_eval(baseline, [(True, 'evidence', 0), (True, 'evidence', 0),
                          (False, 'evidence', 0), (False, 'evidence', 0)])
    grpo = write_run(tmp_path, 'grpo_run', 'grpo',
                     [(True, 'evidence', 1), (True, 'evidence', 0),
                      (False, 'llm', 0), (False, 'evidence', 0)])
    # DAPO routes one more unanswerable example to <llm>. Two unanswerable examples, so
    # that class goes 0.5 -> 1.0; the answerable class is unchanged. Balanced accuracy is
    # the mean of the two class rates, so the head-to-head gap is +0.25.
    dapo = write_run(tmp_path, 'dapo_run', 'dapo',
                     [(True, 'evidence', 1), (True, 'evidence', 0),
                      (False, 'llm', 0), (False, 'llm', 0)])
    result = compare(baseline, [grpo, dapo], tmp_path / 'out')
    head = result['head_to_head']
    assert head['direction'] == 'dapo minus grpo'
    assert head['balanced_accuracy_delta'] == pytest.approx(0.25)
    assert (head['better_on'], head['worse_on'], head['tied_on']) == (1, 0, 3)
    assert [row['optimizer'] for row in result['metric_table']] == ['none', 'grpo', 'dapo']
    for name in ['optimizer_comparison.json', 'optimizer_comparison.md',
                 'optimizer_comparison.csv', 'optimizer_comparison.png']:
        assert (tmp_path / 'out' / name).stat().st_size > 0
    text = (tmp_path / 'out' / 'optimizer_comparison.md').read_text()
    assert 'dapo minus grpo: **+25.00 percentage points**' in text
