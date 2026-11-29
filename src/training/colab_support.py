"""Shared Colab prompt preparation, generation, scoring and durable diagnostics.

No ML imports at module scope: analysis and unit tests need no model download.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from statistics import mean

from src.common.parse import parse_response
from src.common.types import Sample
from src.eval.evaluate import _score
from src.prompts.templates import build_prompt
from src.rewards.audit import audit_batch
from src.rewards.r0_grace import r0_grace
from src.rewards.r1_cost_sensitive import r1_cost_sensitive
from src.rewards.r2_hard_gated import r2_hard_gated

REWARDS = {"r0": r0_grace, "r1": r1_cost_sensitive, "r2": r2_hard_gated}


def event(stage, **fields):
    print(f"[{time.strftime('%H:%M:%S')}] {stage}: " + json.dumps(fields, default=str), flush=True)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def append_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, default=str) + '\n')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_prompt(tokenizer, prompt):
    # Render once, store as a string so TRL does not reapply its template.
    # Non-thinking mode reserves the completion budget for the tagged answer.
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def load_samples(path, tokenizer=None, max_prompt_length=None):
    samples, prompts, dropped = [], [], []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row.pop('prompt', None)
        sample = Sample(**row)
        prompt = build_prompt(sample.question, sample.retrieved_passages)
        if tokenizer is not None:
            prompt = render_prompt(tokenizer, prompt)
        if max_prompt_length is not None:
            if tokenizer is None:
                raise ValueError('Context filtering requires a tokenizer')
            if len(tokenizer.encode(prompt, add_special_tokens=False)) > max_prompt_length:
                dropped.append(sample.sample_id)
                continue
        samples.append(sample)
        prompts.append(prompt)
    if not samples or {s.is_answerable for s in samples} != {True, False}:
        raise ValueError('Split must retain both answerability classes after context filtering')
    event('split loaded', file=str(path), retained=len(samples),
          answerable=sum(s.is_answerable for s in samples), dropped=len(dropped))
    return samples, prompts, dropped


def balanced_probe(samples, prompts, size=32, seed=0):
    if size < 2:
        raise ValueError('Probe size must be at least two')
    rng = random.Random(seed)
    groups = [[i for i, s in enumerate(samples) if s.is_answerable == label]
              for label in (True, False)]
    selected = []
    for group in groups:
        rng.shuffle(group)
        selected.extend(group[:max(1, size // 2)])
    return [samples[i] for i in selected], [prompts[i] for i in selected]


def generate_responses(model, tokenizer, prompts, max_new_tokens, *, temperature=0.0,
                       num_generations=1, verbose=True):
    import torch
    responses, lengths, truncated = [], [], []
    was_training = model.training
    model.eval()
    started = time.monotonic()
    try:
        with torch.inference_mode():
            for i, prompt in enumerate(prompts):
                inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                kwargs = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                              num_return_sequences=num_generations, use_cache=True,
                              pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id)
                if temperature > 0:
                    kwargs.update(temperature=temperature, top_p=1.0, top_k=0)
                outputs = model.generate(**inputs, **kwargs)
                eos = model.generation_config.eos_token_id
                eos_ids = set(eos if isinstance(eos, list) else [eos])
                eos_ids.add(tokenizer.eos_token_id)
                for output in outputs:
                    ids = output[inputs['input_ids'].shape[1]:].tolist()
                    stop = next((j for j, token in enumerate(ids) if token in eos_ids), None)
                    length = len(ids) if stop is None else stop + 1
                    responses.append(tokenizer.decode(ids[:length], skip_special_tokens=True))
                    lengths.append(length)
                    truncated.append(stop is None and len(ids) >= max_new_tokens)
                if verbose:
                    event('generation', completed=i + 1, total=len(prompts),
                          elapsed_s=round(time.monotonic() - started, 1),
                          path=parse_response(responses[-1]).path,
                          answer=parse_response(responses[-1]).answer[:100])
    finally:
        model.train(was_training)
    return responses, lengths, truncated


def score_outputs(samples, responses, lengths=None, truncated=None):
    if len(samples) != len(responses):
        raise ValueError('Sample/response alignment mismatch')
    rows, metrics = _score(samples, responses)
    audit = audit_batch([(r, s.question) for s, r in zip(samples, responses)],
                        [s.retrieved_passages for s in samples])
    reward_values = {name: [fn(r, s)[0] for s, r in zip(samples, responses)]
                     for name, fn in REWARDS.items()}
    audit['mean_rewards'] = {name: mean(values) for name, values in reward_values.items()}
    # Stronger audit alongside legacy containment: a passage number is not a sentence.
    ev = [parse_response(r) for r in responses if parse_response(r).path == 'evidence']
    audit['numeric_only_evidence_rate'] = (
        mean(all(q.strip().isdigit() for q in p.quoted_evidence) for p in ev) if ev else None)
    metrics['format_valid_rate'] = 1 - metrics['path_shares']['invalid']
    metrics['mean_rewards'] = audit['mean_rewards']
    metrics['routing_by_class'] = {}
    for label in (True, False):
        subset = [r for r in rows if r['is_answerable'] == label]
        metrics['routing_by_class']['answerable' if label else 'unanswerable'] = {
            path: sum(r['path'] == path for r in subset) / len(subset) if subset else None
            for path in ('evidence', 'llm', 'invalid')}
    if lengths is not None:
        metrics['mean_completion_tokens'] = mean(lengths)
    if truncated is not None:
        metrics['truncated_rate'] = mean(truncated)
    for i, (s, row) in enumerate(zip(samples, rows)):
        row.update(question=s.question, gold_answer=s.gold_answer,
                   rewards={name: values[i] for name, values in reward_values.items()})
        if lengths is not None:
            row['completion_tokens'] = lengths[i]
        if truncated is not None:
            row['truncated'] = truncated[i]
    return rows, metrics, audit


def evaluate_model(model, tokenizer, samples, prompts, output, completion_budget, **metadata):
    start = time.monotonic()
    responses, lengths, truncated = generate_responses(model, tokenizer, prompts, completion_budget)
    rows, metrics, audit = score_outputs(samples, responses, lengths, truncated)
    metrics.update(elapsed_s=time.monotonic() - start, **metadata)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'audit.json', audit)
    (output / 'predictions.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    event('evaluation complete', output=output, **metrics)
    return metrics


def install_cached_generation(model):
    """Keep TRL's rollout generation out of gradient-checkpointed training mode.

    Only the generate call changes mode. Loss/log-probability forward passes retain
    their original training state. Restore individual module flags even on error.
    """
    if getattr(model, '_colab_cached_generation_installed', False):
        return
    original_generate = model.generate

    def cached_generate(*args, **kwargs):
        modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            kwargs['use_cache'] = True
            return original_generate(*args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training

    model.generate = cached_generate
    model._colab_cached_generation_installed = True
