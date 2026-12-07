"""Portable six-adapter evaluation. All project code and assets live under ROOT."""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ROOT = Path(__file__).resolve().parents[1]
from validation_support.common.types import Sample
from validation_support.common.parse import parse_response
from validation_support.prompts.templates import build_prompt
from validation_support.eval.metrics import exact_match
from validation_support.rewards.audit import audit_batch
from validation_support.rewards.r0_grace import r0_grace
from validation_support.rewards.r1_cost_sensitive import r1_cost_sensitive
from validation_support.rewards.r2_hard_gated import r2_hard_gated
REWARDS = {'r0': r0_grace, 'r1': r1_cost_sensitive, 'r2': r2_hard_gated}


def load_catalog():
    return json.loads((ROOT / 'catalog.json').read_text())


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(include_base=True):
    manifest = json.loads((ROOT / 'asset_manifest.json').read_text())
    checked = 0
    for relative, entry in manifest.items():
        if not include_base and relative.startswith('assets/base_model/'):
            continue
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing bundled asset: {relative}. For base weights run fetch_base.py.')
        if path.is_symlink() or file_hash(path) != entry['sha256']:
            raise ValueError(f'Bundled asset changed or is a symlink: {relative}')
        checked += 1
    return {'checked_files': checked, 'base_checked': include_base}


def ensure_base(download=False):
    catalog = load_catalog()
    folder = ROOT / catalog['base_model']['path']
    manifest = json.loads((ROOT / 'asset_manifest.json').read_text())
    required = {k: v for k, v in manifest.items() if k.startswith(catalog['base_model']['path'] + '/')}
    missing = [key for key in required if not (ROOT / key).is_file()]
    if missing and not download:
        raise FileNotFoundError('Base weights are missing. Run python fetch_base.py, or set DOWNLOAD_BASE_IF_MISSING=True in the notebook.')
    if missing:
        from huggingface_hub import snapshot_download
        print('Downloading pinned base revision:', catalog['base_model']['revision'], flush=True)
        snapshot_download(catalog['base_model']['model_id'], revision=catalog['base_model']['revision'],
                          local_dir=folder, cache_dir=ROOT / 'assets/hf_cache',
                          allow_patterns=[Path(key).name for key in required])
    for key, expected in required.items():
        if file_hash(ROOT / key) != expected['sha256']:
            raise ValueError(f'Base file hash mismatch: {key}')
    return folder


def sample_rows():
    path = ROOT / load_catalog()['validation_path']
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Validation IDs are not unique')
    return rows


def score_prediction(sample, raw, **details):
    parsed = parse_response(raw)
    return dict(sample_id=sample.sample_id, question=sample.question, gold_answer=sample.gold_answer,
                is_answerable=sample.is_answerable, path=parsed.path, answer=parsed.answer,
                quoted_evidence=parsed.quoted_evidence, raw_response=raw,
                format_valid=parsed.format_valid,
                em=exact_match(parsed.answer, sample.gold_answer) if sample.is_answerable else 0.0,
                rewards={key: fn(raw, sample)[0] for key, fn in REWARDS.items()}, **details)


def summarize(predictions, samples):
    if not predictions:
        raise ValueError('No predictions to score')
    if [p['sample_id'] for p in predictions] != [s.sample_id for s in samples]:
        raise ValueError('Prediction/sample IDs or ordering differ')
    answerable = [p for p in predictions if p['is_answerable']]
    unanswerable = [p for p in predictions if not p['is_answerable']]
    if not answerable or not unanswerable:
        raise ValueError('Validation must include both answerability classes')
    em = mean(p['em'] for p in answerable)
    abstention = mean(p['path'] == 'llm' for p in unanswerable)
    metrics = dict(n=len(predictions), n_answerable=len(answerable), n_unanswerable=len(unanswerable),
        em_answerable=em, abstention_unanswerable=abstention, balanced_accuracy=(em + abstention) / 2,
        format_valid_rate=mean(p['path'] != 'invalid' for p in predictions),
        path_shares={route: mean(p['path'] == route for p in predictions) for route in ['evidence','llm','invalid']},
        routing_by_class={label: {route: mean(p['path'] == route for p in group) for route in ['evidence','llm','invalid']}
                          for label, group in [('answerable', answerable), ('unanswerable', unanswerable)]},
        mean_rewards={key: mean(p['rewards'][key] for p in predictions) for key in REWARDS})
    if all('completion_tokens' in p for p in predictions):
        metrics['mean_completion_tokens'] = mean(p['completion_tokens'] for p in predictions)
    if all('truncated' in p for p in predictions):
        metrics['truncated_rate'] = mean(p['truncated'] for p in predictions)
    audit = audit_batch([(p['raw_response'], s.question) for p, s in zip(predictions, samples)],
                        [s.retrieved_passages for s in samples])
    audit['mean_rewards'] = metrics['mean_rewards']
    evidence = [parse_response(p['raw_response']) for p in predictions if p['path'] == 'evidence']
    audit['numeric_only_evidence_rate'] = (mean(all(q.strip().isdigit() for q in p.quoted_evidence) for p in evidence)
                                           if evidence else None)
    return metrics, audit


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


class Validator:
    def __init__(self, device='auto', max_prompt_tokens=2048, max_new_tokens=512, cpu_threads=4):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.catalog = load_catalog()
        self.base_path = ROOT / self.catalog['base_model']['path']
        if not (self.base_path / 'model.safetensors').is_file():
            raise FileNotFoundError('Run fetch_base.py to populate the pinned local base weights.')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        if device not in ('cpu', 'cuda', 'mps'):
            raise ValueError('Device must be auto, cpu, mps or cuda')
        self.device = device
        if device == 'cpu':
            torch.set_num_threads(max(1, min(cpu_threads, os.cpu_count() or 1)))
        native_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False)
        self.dtype = torch.bfloat16 if native_bf16 else torch.float16 if device != 'cpu' else torch.float32
        self.max_prompt_tokens, self.max_new_tokens = max_prompt_tokens, max_new_tokens
        if max_prompt_tokens < 1 or max_new_tokens < 1:
            raise ValueError('Token limits must be positive')
        self.loaded_adapters = set()
        # All adapters were checked to have identical tokenizer semantics. Adapters
        # can differ in saved padding state, which we override explicitly here.
        tokenizer_folder = ROOT / self.catalog['models']['GRPO_R0']['adapter_path']
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_folder, local_files_only=True, padding_side='left')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f'Loading local Qwen3-0.6B on {device}, dtype={self.dtype}', flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.base_path, local_files_only=True,
                            torch_dtype=self.dtype, attn_implementation='sdpa').to(device).eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = True
        self.info = dict(base_model=self.catalog['base_model']['model_id'], base_revision=self.catalog['base_model']['revision'],
                         device=device, dtype=str(self.dtype), trainable_parameters=0)
        print('Base ready. Adapters load only when selected.', flush=True)

    def load_adapter(self, key):
        if key == 'Baseline' or key in self.loaded_adapters:
            return
        if key not in self.catalog['models']:
            raise ValueError(f'Unknown model: {key}')
        from peft import PeftModel
        folder = ROOT / self.catalog['models'][key]['adapter_path']
        config = json.loads((folder / 'adapter_config.json').read_text())
        if (config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none' or config.get('modules_to_save')
                or config.get('lora_bias', False) or config['base_model_name_or_path'] != self.info['base_model']):
            raise ValueError('The baseline comparison requires unmerged zero-bias LoRA for the same base model')
        if not self.loaded_adapters:
            self.model = PeftModel.from_pretrained(self.model, folder, adapter_name=key, is_trainable=False, local_files_only=True)
        else:
            self.model.load_adapter(folder, adapter_name=key, is_trainable=False, local_files_only=True)
        self.loaded_adapters.add(key)
        self.model.eval()
        self.model.requires_grad_(False)
        print('Loaded', key, 'from', folder, flush=True)

    def prepare(self, max_samples=None, seed=0):
        from random import Random
        prepared, dropped = [], []
        for row in sample_rows():
            sample = Sample(**{key: value for key, value in row.items() if key != 'prompt'})
            text = build_prompt(sample.question, sample.retrieved_passages)
            prompt = self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            if tokens > self.max_prompt_tokens:
                dropped.append(sample.sample_id)
            else:
                prepared.append((sample, prompt, tokens))
        full_count = len(prepared)
        if max_samples is not None:
            if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 2:
                raise ValueError('MAX_SAMPLES must be None or an integer >= 2')
            size = min(max_samples, full_count)
            rng = Random(seed)
            groups = [[i for i, item in enumerate(prepared) if item[0].is_answerable == label] for label in (True,False)]
            for group in groups: rng.shuffle(group)
            count_first = min(len(groups[0]), (size + 1) // 2)
            count_second = min(len(groups[1]), size - count_first)
            remaining = size - count_first - count_second
            count_first += min(remaining, len(groups[0]) - count_first)
            selected = sorted(groups[0][:count_first] + groups[1][:count_second])
            prepared = [prepared[i] for i in selected]
        if {item[0].is_answerable for item in prepared} != {True, False}:
            raise ValueError('Selected validation set must include both classes')
        info = dict(prepared_rows=len(sample_rows()), retained_before_subset=full_count, evaluated=len(prepared),
                    dropped_sample_ids=dropped, subset=max_samples is not None and len(prepared) < full_count,
                    n_answerable=sum(item[0].is_answerable for item in prepared), seed=seed)
        print('Validation split:', json.dumps(info), flush=True)
        return prepared, info

    def _sync(self):
        import torch
        if self.device == 'cuda': torch.cuda.synchronize()
        elif self.device == 'mps': torch.mps.synchronize()

    def generate_one(self, prompt, key):
        import torch
        from transformers import GenerationConfig
        self.load_adapter(key)
        previous = self.model.active_adapter if self.loaded_adapters else None
        if key != 'Baseline': self.model.set_adapter(key)
        self.model.eval()
        self.model.requires_grad_(False)
        context = self.model.disable_adapter() if key == 'Baseline' and self.loaded_adapters else nullcontext()
        try:
            inputs = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(self.device)
            eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            config = GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True,
                    eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id)
            self._sync(); started = time.monotonic()
            with torch.inference_mode(), context:
                ids = self.model.generate(**inputs, generation_config=config, use_model_defaults=False,
                                          do_sample=False)[0, inputs['input_ids'].shape[1]:].tolist()
            self._sync()
            return self.tokenizer.decode(ids, skip_special_tokens=True), dict(completion_tokens=len(ids),
                truncated=not any(token in eos_ids for token in ids) and len(ids) >= self.max_new_tokens,
                elapsed_s=time.monotonic() - started)
        finally:
            if previous is not None: self.model.set_adapter(previous)
            self.model.requires_grad_(False)

    def evaluate(self, key, prepared, split_info, output, log_every=10):
        if key != 'Baseline' and key not in self.catalog['models']:
            raise ValueError(f'Unknown model: {key}')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        settings = dict(model=key, **self.info, **split_info,
                        adapter=self.catalog['models'].get(key), prompt_protocol=self.catalog['prompt_protocol'],
                        max_prompt_length=self.max_prompt_tokens, max_new_tokens=self.max_new_tokens,
                        split_sha256=self.catalog['validation_sha256'], decoding='greedy', inference_only=True)
        write_json(output / 'settings.json', settings)
        write_json(output / 'status.json', {'status': 'running', 'completed': 0})
        rows = []; started = time.monotonic()
        try:
            with (output / 'predictions.jsonl').open('w', encoding='utf-8') as handle:
                for i, (sample, prompt, tokens) in enumerate(prepared, 1):
                    raw, details = self.generate_one(prompt, key)
                    row = score_prediction(sample, raw, prompt_tokens=tokens, **details)
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n');handle.flush()
                    rows.append(row)
                    if i == 1 or i % max(1, log_every) == 0 or i == len(prepared):
                        elapsed = time.monotonic() - started
                        print(f'[{key}] {i}/{len(prepared)} | {elapsed:.1f}s | ETA {elapsed / i * (len(prepared)-i):.1f}s | '
                              f"{row['path']} | {row['answer'][:80]}", flush=True)
                        write_json(output / 'status.json', {'status': 'running', 'completed': i})
            metrics, audit = summarize(rows, [item[0] for item in prepared])
            metrics.update(**settings, elapsed_s=time.monotonic() - started)
            write_json(output / 'metrics.json', metrics);write_json(output / 'audit.json', audit)
            write_json(output / 'status.json', {'status': 'complete', 'completed': len(rows)})
            return metrics
        except BaseException:
            write_json(output / 'status.json', {'status': 'interrupted', 'completed': len(rows)})
            raise


def display_metrics(metrics):
    print(metrics['model'])
    for key, label in [('balanced_accuracy','Balanced accuracy'), ('em_answerable','Answerable EM'),
                       ('abstention_unanswerable','Correct abstention'), ('format_valid_rate','Format valid')]:
        print(f'  {label}: {metrics[key]:.2%}')
    print(f"  Evaluated: {metrics['n']} | answerable: {metrics['n_answerable']} | unanswerable: {metrics['n_unanswerable']}")


def run_validation(model_keys, *, include_baseline=True, device='auto', max_samples=None,
                   max_new_tokens=512, max_prompt_tokens=2048, seed=0, log_every=10):
    from datetime import datetime, timezone
    from importlib.metadata import version
    model_keys = list(dict.fromkeys(model_keys))
    if not model_keys or any(key not in load_catalog()['models'] for key in model_keys):
        raise ValueError('Select at least one trained model key from catalog.json')
    validator = Validator(device=device, max_new_tokens=max_new_tokens, max_prompt_tokens=max_prompt_tokens)
    prepared, split_info = validator.prepare(max_samples=max_samples, seed=seed)
    run_dir = ROOT / 'outputs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir.mkdir(parents=True)
    write_json(run_dir / 'environment.json', {name: version(name) for name in
               ['torch','transformers','peft','accelerate','safetensors','rouge-score','numpy','matplotlib']})
    collected = {}
    try:
        for key in (['Baseline'] if include_baseline else []) + model_keys:
            collected[key] = validator.evaluate(key, prepared, split_info, run_dir / key, log_every=log_every)
            display_metrics(collected[key])
        write_json(run_dir / 'comparison.json', collected)
        from validation_support.plots import plot_comparison
        plot_comparison(collected, run_dir / 'validation_summary.png')
        assert not any(p.requires_grad for p in validator.model.parameters())
        print('Validation complete:', run_dir, flush=True)
        return run_dir, collected
    finally:
        del validator
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()
