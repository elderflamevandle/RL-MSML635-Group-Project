"""Single-GPU LoRA GRPO or DAPO with original-style settings and learning diagnostics.

``--optimizer grpo`` is the existing baseline, unchanged. ``--optimizer dapo`` keeps the
same reward, model, data and LoRA settings and swaps in DAPO's Clip-Higher, token-level
loss, KL removal, overlong filtering and dynamic sampling. See src/training/dapo.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common.parse import parse_response
from src.training.colab_support import (
    REWARDS, append_json, balanced_probe, evaluate_model, event, file_hash,
    generate_responses, install_cached_generation, load_samples, render_prompt, write_json,
)
from src.common.types import Sample
from src.rewards.overlong import completion_lengths, soft_overlong_penalty
from src.training.dapo import (
    DAPOSettings, LEGACY_COMPATIBLE_DEFAULTS, dapo_trainer_class, optimizer_overrides,
)


def make_reward(reward_name, journal=None, step=None, group_size=None, observer=None,
                *, overlong=None):
    """Reward callable for TRL.

    ``overlong`` enables DAPO's soft overlong punishment. It is off by default so the
    stored reward stays exactly R0/R1/R2 and GRPO-vs-DAPO isolates the optimizer.
    """
    def project_reward(completions, sample_json, **kwargs):
        if len(completions) != len(sample_json):
            raise ValueError('Completion/sample alignment mismatch')
        lengths = (completion_lengths(completions, kwargs.get('completion_ids'))
                   if overlong else None)
        values = []
        for i, (text, raw) in enumerate(zip(completions, sample_json)):
            sample = Sample(**json.loads(raw))
            reward, parts = REWARDS[reward_name](text, sample)
            if overlong:
                penalty = soft_overlong_penalty(lengths[i], **overlong)
                parts['completion_tokens'] = lengths[i]
                parts['overlong_penalty'] = penalty
                parts['task_reward'] = reward
                reward += penalty
            values.append(reward)
            if journal is not None:
                append_json(journal, dict(step=step() if step else None,
                    sample_id=sample.sample_id, is_answerable=sample.is_answerable,
                    reward=reward, parts=parts, response=text))
        if group_size is not None:
            health = signal_check(values, group_size)
            health['format_valid_rate'] = mean(parse_response(text).format_valid for text in completions)
            health['step'] = step() if step else None
            if journal is not None:
                append_json(Path(journal).with_name('rollout_health.jsonl'), health)
            if observer is not None:
                observer(health)
            event('sampled rollout groups', **health)
        return values
    project_reward.__name__ = reward_name
    return project_reward


def training_rows(path, tokenizer, max_prompt_length):
    rows, dropped = [], 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = render_prompt(tokenizer, row.pop('prompt'))
        if len(tokenizer.encode(prompt, add_special_tokens=False)) > max_prompt_length:
            dropped += 1
            continue
        rows.append({'prompt': prompt, 'sample_json': json.dumps(row)})
    if len(rows) < 2:
        raise ValueError('Fewer than two prompts fit the context limit; increase --max-prompt-length')
    if {json.loads(r['sample_json'])['is_answerable'] for r in rows} != {True, False}:
        raise ValueError('Context filtering removed one answerability class')
    event('training context filter', retained=len(rows), dropped=dropped)
    return rows


def signal_check(values, group_size):
    groups = [values[i:i + group_size] for i in range(0, len(values), group_size)]
    if group_size < 2 or not groups or any(len(g) != group_size for g in groups):
        raise ValueError('Expected complete rollout groups of at least two')
    stds = [pstdev(g) for g in groups]
    return {'mean_reward': mean(values), 'reward_std': pstdev(values),
            'groups': len(groups), 'fraction_groups_zero_std': mean(s == 0 for s in stds),
            'has_learning_signal': any(s > 0 for s in stds)}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--train-file', type=Path, default=Path('data/cache/colab/train.jsonl'))
    ap.add_argument('--val-file', type=Path, default=Path('data/cache/colab/val.jsonl'))
    ap.add_argument('--reward', choices=REWARDS, default='r0')
    ap.add_argument('--optimizer', choices=['grpo', 'dapo'], default='grpo')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--max-prompt-length', type=int, default=2048)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    ap.add_argument('--num-generations', type=int, default=4)
    # Microbatch one; four prompts x four responses = 16 accumulated sequences.
    # The full server batch remains available with eight generations and accumulation=256.
    ap.add_argument('--gradient-accumulation-steps', type=int, default=16)
    ap.add_argument('--learning-rate', type=float, default=1e-5)
    ap.add_argument('--beta', type=float, default=0.001)
    ap.add_argument('--temperature', type=float, default=0.9)
    ap.add_argument('--lora-rank', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--eval-every', type=int, default=5)
    ap.add_argument('--probe-size', type=int, default=32)
    ap.add_argument('--save-every', type=int, default=1)
    ap.add_argument('--no-signal-patience', type=int, default=5)
    ap.add_argument('--skip-preflight', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output', type=Path, default=Path('results/colab_grpo'))
    ap.add_argument('--resume', default=None, help='Path to checkpoint-* from this run')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    dapo = ap.add_argument_group(
        'DAPO', 'Used only with --optimizer dapo. Defaults follow configs/r0_dapo.yaml.')
    dapo.add_argument('--clip-ratio-low', type=float, default=0.2)
    dapo.add_argument('--clip-ratio-high', type=float, default=0.28,
                      help='Clip-Higher upper bound; must be >= --clip-ratio-low')
    dapo.add_argument('--no-dynamic-sampling', dest='dynamic_sampling', action='store_false',
                      help='Keep zero-variance groups instead of redrawing them')
    dapo.add_argument('--max-resample-attempts', type=int, default=4,
                      help='Replacement prompts drawn for one zero-variance group')
    dapo.add_argument('--max-zero-std-fraction', type=float, default=0.0,
                      help='Tolerated fraction of zero-variance groups per generation batch')
    dapo.add_argument('--no-overlong-filtering', dest='overlong_filtering', action='store_false',
                      help='Let truncated completions contribute to the loss')
    dapo.add_argument('--no-token-level-loss', dest='token_level_loss', action='store_false',
                      help='Use GRPO per-sequence loss normalization instead')
    dapo.add_argument('--dapo-kl-coef', type=float, default=0.0,
                      help='DAPO removes the KL term; non-zero reinstates it')
    dapo.add_argument('--overlong-buffer-tokens', type=int, default=0,
                      help='Soft overlong punishment width. Non-zero CHANGES the reward '
                           'function, so such a run is not a pure R0/R1/R2 comparison')
    dapo.add_argument('--overlong-penalty', type=float, default=1.0)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if min(args.steps, args.max_prompt_length, args.max_new_tokens, args.eval_every,
           args.save_every, args.no_signal_patience, args.lora_rank, args.lora_alpha) < 1:
        ap.error('Steps, token limits, rank and intervals must be positive')
    if (args.num_generations < 2 or args.probe_size < 2 or args.temperature <= 0
            or args.beta < 0 or args.learning_rate <= 0):
        ap.error('Invalid generation, probe or optimization settings')
    if args.gradient_accumulation_steps < args.num_generations or args.gradient_accumulation_steps % args.num_generations:
        ap.error('Accumulation must be a positive multiple of num-generations')
    try:
        dapo_settings = DAPOSettings(
            clip_ratio_low=args.clip_ratio_low, clip_ratio_high=args.clip_ratio_high,
            dynamic_sampling=args.dynamic_sampling,
            max_resample_attempts=args.max_resample_attempts,
            max_zero_std_fraction=args.max_zero_std_fraction,
            overlong_filtering=args.overlong_filtering,
            token_level_loss=args.token_level_loss, kl_coef=args.dapo_kl_coef,
            overlong_buffer_tokens=args.overlong_buffer_tokens,
            overlong_penalty=args.overlong_penalty)
    except ValueError as error:
        ap.error(str(error))
    if args.overlong_buffer_tokens > args.max_new_tokens:
        ap.error('Overlong buffer cannot exceed --max-new-tokens')
    is_dapo = args.optimizer == 'dapo'
    overrides = optimizer_overrides(args.optimizer, dapo_settings, grpo_kl_coef=args.beta)
    # Soft overlong punishment is a reward change, so it is only ever applied on request.
    overlong = (dict(max_completion_length=args.max_new_tokens,
                     buffer_tokens=dapo_settings.overlong_buffer_tokens,
                     penalty=dapo_settings.overlong_penalty)
                if is_dapo and dapo_settings.changes_reward else None)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    use_cpu = args.device == 'cpu'
    if not use_cpu and not torch.cuda.is_available():
        raise RuntimeError('Select Runtime > Change runtime type > GPU in Colab')
    bf16 = not use_cpu and torch.cuda.is_bf16_supported()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = training_rows(args.train_file, tokenizer, args.max_prompt_length)
    val_samples, val_prompts, dropped = load_samples(args.val_file, tokenizer, args.max_prompt_length)
    train_ids = {json.loads(row['sample_json'])['sample_id'] for row in rows}
    if train_ids & {s.sample_id for s in val_samples}:
        raise ValueError('Train/validation IDs overlap')
    probe_samples, probe_prompts = balanced_probe(val_samples, val_prompts, args.probe_size, args.seed)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_config.update(optimizer_settings=overrides, reward_is_unmodified=overlong is None,
                      dynamic_sampling_active=is_dapo and dapo_settings.dynamic_sampling,
                      precision='bfloat16' if bf16 else 'float32' if use_cpu else 'float16',
                      train_sha256=file_hash(args.train_file), val_sha256=file_hash(args.val_file),
                      prompt_protocol='chat_non_thinking_v1', train_retained=len(rows),
                      val_retained=len(val_samples), val_dropped=dropped,
                      unique_prompts_per_update=args.gradient_accumulation_steps // args.num_generations)
    config_path = args.output / 'run_config.json'
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.parent != args.output.resolve():
            raise ValueError('Resume checkpoint must belong to this output directory')
        checkpoint_state = json.loads((checkpoint / 'trainer_state.json').read_text())
        if args.steps <= checkpoint_state['global_step']:
            raise ValueError('Total requested steps must exceed the resume checkpoint step')
        previous = json.loads(config_path.read_text())
        for key in run_config:
            if key in ('resume', 'steps', 'skip_preflight') or previous.get(key) == run_config[key]:
                continue
            # A checkpoint predating the DAPO options is resumable while the new value
            # is the one that reproduces the old behaviour.
            if key not in previous and key in LEGACY_COMPATIBLE_DEFAULTS \
                    and run_config[key] == LEGACY_COMPATIBLE_DEFAULTS[key]:
                continue
            raise ValueError(f'Resume changes {key}; start a new run instead')
    elif config_path.exists():
        raise ValueError('Output already contains a run; use --resume or a new output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(config_path, run_config)
    all_train_ids = {json.loads(line)['sample_id'] for line in args.train_file.read_text().splitlines() if line.strip()}
    write_json(args.output / 'context_filter.json', {
        'train_retained_sample_ids': sorted(train_ids),
        'train_dropped_sample_ids': sorted(all_train_ids - train_ids),
        'val_retained_sample_ids': [s.sample_id for s in val_samples],
        'val_dropped_sample_ids': dropped})
    event('training configuration', **run_config)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=(torch.float32 if use_cpu else torch.bfloat16 if bf16 else torch.float16),
        attn_implementation='sdpa').to(args.device)
    write_json(args.output / 'environment.json', {
        'torch': torch.__version__, 'device': args.device,
        'gpu': torch.cuda.get_device_name(0) if not use_cpu else None,
        'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / 2**30 if not use_cpu else None,
        **{name: __import__(name).__version__ for name in ['transformers', 'trl', 'peft', 'datasets']}})

    if not args.resume and not args.skip_preflight:
        # Inspect sampled training groups, not held-out data. Never tune rewards on validation.
        candidates = [json.loads(row['sample_json']) for row in rows]
        check_rows = []
        for label in (True, False):
            check_rows.extend([i for i, row in enumerate(candidates) if row['is_answerable'] == label][:2])
        sampled, lengths, truncated = generate_responses(
            model, tokenizer, [rows[i]['prompt'] for i in check_rows], args.max_new_tokens,
            temperature=args.temperature, num_generations=args.num_generations)
        repeated = [rows[i]['sample_json'] for i in check_rows for _ in range(args.num_generations)]
        # completion_lengths only reads len(ids), so measured lengths stand in for the ids
        # TRL would supply. This keeps preflight rewards identical to training rewards.
        values = make_reward(args.reward, args.output / 'preflight_rollouts.jsonl',
                             overlong=overlong)(
            sampled, repeated, completion_ids=[[0] * n for n in lengths] if overlong else None)
        health = signal_check(values, args.num_generations)
        health.update(format_valid_rate=mean(parse_response(r).format_valid for r in sampled),
                      truncated_rate=mean(truncated), mean_completion_tokens=mean(lengths))
        write_json(args.output / 'preflight.json', health)
        event('preflight sampling health', **health)
        if not health['has_learning_signal']:
            raise RuntimeError('No within-prompt reward variation in sampled training groups. '
                               'Inspect preflight_rollouts.jsonl; fix formatting, token budget or data before training. '
                               'Choose a new output directory after fixing the cause.')
    set_seed(args.seed)  # Preflight sampling must not change training seed.
    probe_metadata = dict(inference_dtype=str(model.dtype), split_sha256=file_hash(args.val_file), prompt_protocol='chat_non_thinking_v1',
                          max_prompt_length=args.max_prompt_length, max_new_tokens=args.max_new_tokens)

    options = args
    pending_health = []
    pending_sampling = []

    class Diagnostics(TrainerCallback):
        def __init__(self):
            self.zero_steps = 0
            self.stopped = False

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or 'loss' not in logs:
                return
            record = dict(logs, step=state.global_step)
            if pending_health:
                record.update(
                    frac_reward_zero_std=mean(h['fraction_groups_zero_std'] for h in pending_health),
                    rollout_format_valid_rate=mean(h['format_valid_rate'] for h in pending_health))
                pending_health.clear()
            if pending_sampling:
                # Groups the optimizer actually used, after dynamic sampling redrew the
                # zero-variance ones. frac_reward_zero_std above is measured pre-filter.
                record.update(
                    dapo_resample_attempts=mean(r['attempts'] for r in pending_sampling),
                    dapo_discarded_groups=sum(r['attempts'] - 1 for r in pending_sampling),
                    dapo_groups_exhausted=sum(not r['accepted'] for r in pending_sampling),
                    dapo_post_filter_zero_std=mean(not r['accepted'] for r in pending_sampling))
                pending_sampling.clear()
            append_json(options.output / 'training_metrics.jsonl', record)
            event('optimizer step', **record)
            if state.global_step % options.eval_every == 0 or state.global_step == options.steps:
                from src.training.colab_plots import plot_progress
                plot_progress(options.output)
                event('progress plot updated', file=options.output / 'progress.png')
            zero = logs.get('grad_norm') == 0
            self.zero_steps = self.zero_steps + 1 if zero else 0
            if logs.get('completions/clipped_ratio', 0) >= 0.9:
                event('WARNING', message='At least 90% of completions reached the token limit')
            if record.get('frac_reward_zero_std', 0) >= 0.99:
                event('WARNING', message='No reward contrast in almost all sampled groups')
            if self.zero_steps >= options.no_signal_patience:
                self.stopped = True
                control.should_training_stop = True
                control.should_save = True
                event('STOP', message='Consecutive zero-gradient steps; inspect rollout diagnostics',
                      consecutive_steps=self.zero_steps)

        def probe(self, model, step):
            # Validation must not perturb dropout/sampling RNG in subsequent training.
            with torch.random.fork_rng(devices=[] if use_cpu else [torch.cuda.current_device()]):
                metrics = evaluate_model(model, tokenizer, probe_samples, probe_prompts,
                    options.output / 'probe' / f'step-{step:06d}', options.max_new_tokens,
                    step=step, **probe_metadata)
            append_json(options.output / 'validation_history.jsonl', metrics)

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.probe(model, state.global_step)

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step % options.eval_every == 0 or state.global_step == options.steps:
                self.probe(model, state.global_step)

    diagnostics = Diagnostics()
    config = GRPOConfig(
        output_dir=str(args.output), max_steps=args.steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.gradient_accumulation_steps,
        generation_batch_size=args.num_generations,
        num_generations=args.num_generations, max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_new_tokens, temperature=args.temperature, top_p=1.0, top_k=0,
        learning_rate=args.learning_rate, **overrides,
        use_vllm=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        bf16=bf16, fp16=not use_cpu and not bf16, use_cpu=use_cpu,
        logging_steps=1, save_steps=args.save_every, save_total_limit=2,
        report_to='none', seed=args.seed, remove_unused_columns=False,
    )
    shared = dict(
        model=model, processing_class=tokenizer, args=config,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=make_reward(args.reward, args.output / 'rollouts.jsonl',
                                 lambda: trainer.state.global_step,
                                 group_size=args.num_generations, observer=pending_health.append,
                                 overlong=overlong),
        peft_config=LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                               target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'),
        callbacks=[diagnostics],
    )
    if is_dapo:
        trainer = dapo_trainer_class()(
            dapo_settings=dapo_settings, dapo_rows=rows, dapo_seed=args.seed,
            dapo_journal=args.output / 'dapo_sampling.jsonl',
            dapo_observer=pending_sampling.append, **shared)
        event('DAPO optimizer configured', clip_ratio_low=dapo_settings.clip_ratio_low,
              clip_ratio_high=dapo_settings.clip_ratio_high,
              dynamic_sampling=dapo_settings.dynamic_sampling,
              max_resample_attempts=dapo_settings.max_resample_attempts,
              reward_is_unmodified=overlong is None, **overrides)
    else:
        trainer = GRPOTrainer(**shared)
        event('GRPO optimizer configured', **overrides)
    install_cached_generation(trainer.model)
    event('rollout generation configured', mode='eval', use_cache=True,
          training_gradient_checkpointing=True)
    trainer.model.print_trainable_parameters()
    result = trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(args.output / 'adapter'))
    tokenizer.save_pretrained(str(args.output / 'adapter'))
    trainer.save_metrics('train', result.metrics)
    trainer.save_state()
    status = dict(status='stopped_zero_gradient' if diagnostics.stopped else 'complete',
                  optimizer=args.optimizer, reward=args.reward,
                  global_step=trainer.state.global_step, requested_steps=args.steps)
    if is_dapo:
        status['dapo'] = trainer.dapo_summary()
    write_json(args.output / 'run_status.json', status)
    event('training finished', step=trainer.state.global_step, adapter=args.output / 'adapter',
          stopped_zero_gradient=diagnostics.stopped)


if __name__ == '__main__':
    main()
