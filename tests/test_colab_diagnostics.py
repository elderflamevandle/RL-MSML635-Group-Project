"""Regression checks for silent no-learning and invalid before/after comparisons."""
import json
from dataclasses import asdict

import pytest

from scripts.analyze_colab import paired_comparison
from scripts.train_colab import build_parser, make_reward, signal_check
from src.common.types import Sample
from src.training.colab_support import balanced_probe, load_samples, score_outputs


def sample(i, answerable=True):
    return Sample(str(i), 'Where is Paris?', ['Paris is in France.'], ['The sea is blue.'],
                  'France', ['Paris is in France.'],
                  ['Paris is in France.'] if answerable else ['The sea is blue.'], answerable)


def prediction(i, answerable, path, em=0):
    return dict(sample_id=str(i), is_answerable=answerable, path=path, em=em,
                answer='France' if em else 'unknown', raw_response=f'{path}:{em}')


def test_signal_requires_within_prompt_variation_not_between_questions():
    assert not signal_check([0, 0, 1.5, 1.5], 2)['has_learning_signal']
    assert signal_check([0, .5, 1.5, 1.5], 2)['has_learning_signal']
    with pytest.raises(ValueError):
        signal_check([0, .5, 1], 2)


def test_short_run_reduces_updates_questions_and_responses():
    args = build_parser().parse_args([])
    assert (args.steps, args.num_generations, args.lora_rank, args.lora_alpha) == (20, 4, 16, 32)
    assert (args.max_prompt_length, args.max_new_tokens, args.beta) == (2048, 512, .001)
    assert args.gradient_accumulation_steps // args.num_generations == 4
    assert args.steps * args.gradient_accumulation_steps == 320
    assert (400 * 32 * 8) // (args.steps * args.gradient_accumulation_steps) == 320
    assert (args.eval_every, args.save_every) == (5, 1)


def test_reward_journal_preserves_sample_alignment_and_components(tmp_path):
    samples = [sample(0), sample(1, False)]
    texts = ['<evidence>Paris is in France.</evidence><answer>France</answer>',
             '<llm>No evidence</llm><answer>unknown</answer>']
    path = tmp_path / 'rollouts.jsonl'
    values = make_reward('r0', path, lambda: 7)(texts, [json.dumps(asdict(s)) for s in samples])
    journal = [json.loads(line) for line in path.read_text().splitlines()]
    assert values == [2.5, 1.5]
    assert [r['sample_id'] for r in journal] == ['0', '1']
    assert all(r['step'] == 7 and r['parts']['correct_path'] for r in journal)


def test_paired_delta_weights_classes_equally_and_is_order_independent():
    before = [prediction(0, True, 'invalid'), prediction(1, True, 'invalid'),
              prediction(2, False, 'invalid')]
    after = [prediction(2, False, 'llm'), prediction(1, True, 'evidence', 1),
             prediction(0, True, 'invalid')]
    _, summary = paired_comparison(before, after)
    assert summary['balanced_accuracy_delta'] == .75  # .5*(1/2) + .5*(1/1)
    assert summary['improved'] == 2
    assert summary['regressed'] == 0
    assert summary['paired_bootstrap_95_ci'][0] <= .75 <= summary['paired_bootstrap_95_ci'][1]
    assert summary == paired_comparison(before, after)[1]


@pytest.mark.parametrize('after', [
    [prediction(0, True, 'invalid')],
    [prediction(0, True, 'invalid'), prediction(0, True, 'invalid')],
    [prediction(0, False, 'invalid'), prediction(1, False, 'invalid')],
])
def test_reject_unmatched_duplicate_or_relabelled_evaluation(after):
    with pytest.raises(ValueError):
        paired_comparison([prediction(0, True, 'invalid'), prediction(1, False, 'invalid')], after)


def test_context_filter_counts_chat_template_tokens_and_never_truncates(tmp_path):
    samples = [sample(0), sample(1, False), sample(2)]
    samples[2].question = 'x' * 2000
    path = tmp_path / 'val.jsonl'
    path.write_text('\n'.join(json.dumps(asdict(s)) for s in samples))
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['enable_thinking'] is False
            return 'CHAT' + messages[0]['content']
        def encode(self, text, **kwargs):
            assert kwargs['add_special_tokens'] is False
            return list(text)
    kept, prompts, dropped = load_samples(path, Tokenizer(), 800)
    assert [s.sample_id for s in kept] == ['0', '1']
    assert dropped == ['2']
    assert all(p.startswith('CHAT') for p in prompts)


def test_fixed_probe_keeps_both_classes_and_is_reproducible():
    samples = [sample(i, i % 3 == 0) for i in range(30)]
    a, prompts = balanced_probe(samples, list(range(30)), 8)
    b, _ = balanced_probe(samples, list(range(30)), 8)
    assert [s.sample_id for s in a] == [s.sample_id for s in b]
    assert sum(s.is_answerable for s in a) == 4
    assert all(int(s.sample_id) == p for s, p in zip(a, prompts))


def test_numeric_evidence_is_flagged_even_when_substring_audit_passes():
    samples = [sample(0), sample(1, False)]
    samples[0].retrieved_passages = ['Paris has 1 landmark.']
    responses = ['<evidence>1</evidence><answer>France</answer>',
                 '<llm>No evidence</llm><answer>unknown</answer>']
    rows, metrics, audit = score_outputs(samples, responses, [10, 12], [False, True])
    assert audit['fabricated_quote_rate'] == 0
    assert audit['numeric_only_evidence_rate'] == 1
    assert metrics['balanced_accuracy'] == 1
    assert metrics['truncated_rate'] == .5
    assert rows[0]['gold_answer'] == 'France'


def test_evaluation_writes_protocol_metadata_and_predictions(tmp_path, monkeypatch):
    from src.training import colab_support
    samples = [sample(0), sample(1, False)]
    responses = ['<evidence>Paris is in France.</evidence><answer>France</answer>',
                 '<llm>No evidence</llm><answer>unknown</answer>']
    monkeypatch.setattr(colab_support, 'generate_responses',
                        lambda *args: (responses, [8, 9], [False, False]))
    metrics = colab_support.evaluate_model(None, None, samples, ['p0', 'p1'], tmp_path, 512,
                                           max_new_tokens=512, prompt_protocol='test')
    assert metrics['max_new_tokens'] == 512
    assert metrics['balanced_accuracy'] == 1
    assert json.loads((tmp_path / 'metrics.json').read_text())['prompt_protocol'] == 'test'
    assert len((tmp_path / 'predictions.jsonl').read_text().splitlines()) == 2


def test_analysis_rejects_mismatched_prompt_protocol_before_plotting(tmp_path):
    from scripts.analyze_colab import analyze
    baseline, run = tmp_path / 'baseline', tmp_path / 'run'
    baseline.mkdir()
    (run / 'evaluation').mkdir(parents=True)
    (baseline / 'metrics.json').write_text(json.dumps({'prompt_protocol': 'raw'}))
    (run / 'evaluation/metrics.json').write_text(json.dumps({'prompt_protocol': 'chat'}))
    with pytest.raises(ValueError, match='prompt_protocol'):
        analyze(baseline, run, tmp_path / 'analysis')


def test_retrieval_preparation_uses_retriever_and_original_distractor_swap(tmp_path, monkeypatch):
    import datasets
    from scripts import prepare_colab
    from src.data import retrievers
    from scripts.build_retrieval import _should_be_unanswerable
    queries = []
    def dataset(name, config, split):
        prefix = split.split('[')[0]
        return [{'id': f'{prefix}-{i}', 'question': f'Where is City{prefix}{i}?', 'answer': 'Country',
                 'context': {'title': [f'City{prefix}{i}', f'Sea{prefix}{i}'],
                             'sentences': [[f'City{prefix}{i} is in Country.'], [f'Sea{prefix}{i} is blue.']]},
                 'supporting_facts': {'title': [f'City{prefix}{i}'], 'sent_id': [0]}}
                for i in range(20)]
    class Retriever:
        def __init__(self, corpus, **kwargs):
            self.corpus = corpus
        def retrieve(self, question, k):
            queries.append(question)
            city = question.split()[-1].rstrip('?')
            gold = next(p for p in self.corpus if city + ' ' in p)
            return [gold] + [p for p in self.corpus if p != gold][:k - 1]
    monkeypatch.setattr(datasets, 'load_dataset', dataset)
    monkeypatch.setattr(retrievers, 'DenseRetriever', Retriever)
    monkeypatch.setattr('sys.argv', ['prepare_colab', '--train-size', '20', '--val-size', '20',
                                    '--dense-device', 'cpu', '--out', str(tmp_path)])
    prepare_colab.main()
    assert len(queries) == 40
    for split in ['train', 'val']:
        rows = [json.loads(line) for line in (tmp_path / f'{split}.jsonl').read_text().splitlines()]
        assert all(len(r['retrieved_passages']) == 5 for r in rows)
        assert all(r['is_answerable'] != _should_be_unanswerable(r['sample_id']) for r in rows)
    assert json.loads((tmp_path / 'manifest.json').read_text())['retriever'] == 'dense'


@pytest.mark.parametrize('fail', [False, True])
def test_rollout_generation_restores_training_modes_and_preserves_checkpointing(fail):
    from types import SimpleNamespace
    from src.training.colab_support import install_cached_generation
    class Model:
        def __init__(self):
            self.training = True
            self.child = SimpleNamespace(training=False, gradient_checkpointing=True)
            self.config = SimpleNamespace(use_cache=False)
        def modules(self):
            return [self, self.child]
        def eval(self):
            for module in self.modules():
                module.training = False
        def generate(self, **kwargs):
            assert all(not m.training for m in self.modules())
            assert kwargs['use_cache'] is True
            assert self.child.gradient_checkpointing is True
            if fail:
                raise RuntimeError('generation failed')
            return 'response'
    model = Model()
    install_cached_generation(model)
    wrapper = model.generate
    install_cached_generation(model)
    assert model.generate is wrapper
    if fail:
        with pytest.raises(RuntimeError, match='generation failed'):
            model.generate(use_cache=False)
    else:
        assert model.generate() == 'response'
    assert model.training is True
    assert model.child.training is False
    assert model.child.gradient_checkpointing is True
    assert model.config.use_cache is False
