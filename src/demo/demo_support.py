"""One frozen base with authoritative GRPO/DAPO LoRA adapters and shared RAG inputs."""
from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import time

# Avoid loading unrelated optional TensorFlow/Flax backends in this inference app.
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

ROOT = Path(__file__).resolve().parent
from demo_core.common.parse import parse_response
from demo_core.eval.metrics import exact_match
from demo_core.prompts.templates import build_prompt
from assets import load_catalog, ensure_base


def passages_from_text(text):
    return [p.strip() for p in re.split(r'\n\s*---\s*\n', text.strip()) if p.strip()]


def model_labels():
    return {'Baseline': 'Vanilla Qwen (baseline)',
            **{key: row['label'] for key, row in load_catalog()['models'].items()}}


class LocalComparison:
    def __init__(self, device='auto', max_prompt_tokens=2048,
                 max_new_tokens=512, cpu_threads=4):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.catalog = load_catalog()
        self.adapter_paths = {key: (ROOT / row['adapter_path']).resolve()
                              for key, row in self.catalog['models'].items()}
        local = self.catalog['base_model']
        reference_tokenizer = None
        for name, folder in self.adapter_paths.items():
            config = json.loads((folder / 'adapter_config.json').read_text())
            if (config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none'
                    or config.get('modules_to_save') or config.get('lora_bias', False)):
                raise ValueError(f'{name}: baseline comparison requires zero-bias LoRA with no saved base modules')
            if config['base_model_name_or_path'] != local['model_id']:
                raise ValueError(f'{name}: adapter and cached base model IDs differ')
            tokenizer_spec = json.loads((folder / 'tokenizer.json').read_text())
            # Saved padding/truncation state can differ between adapters;
            # vocabulary, token IDs, tokenizer configuration and chat template must agree.
            tokenizer_spec.pop('padding', None)
            tokenizer_spec.pop('truncation', None)
            specification = (tokenizer_spec, json.loads((folder / 'tokenizer_config.json').read_text()),
                             (folder / 'chat_template.jinja').read_text())
            if reference_tokenizer is None:
                reference_tokenizer = specification
            elif specification != reference_tokenizer:
                raise ValueError(f'{name}: tokenizer semantics or chat template differ')
        first_name = next(iter(self.adapter_paths))
        adapter = self.adapter_paths[first_name]
        self.base_path = ensure_base(download=False)
        self.base_revision = local['revision']
        if device == 'auto':
            device = ('cuda' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else 'cpu')
        if device not in ('cpu', 'cuda', 'mps'):
            raise ValueError('Device must be auto, cpu, cuda or mps')
        self.device = device
        if device == 'cpu':
            torch.set_num_threads(max(1, min(cpu_threads, os.cpu_count() or 1)))
        self.dtype = (torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False)
                      else torch.float16 if device in ('cuda', 'mps') else torch.float32)
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        print(f'Loading {local["model_id"]} on {device}, dtype={self.dtype}; local files only', flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, padding_side='left')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            self.base_path, local_files_only=True, torch_dtype=self.dtype, attn_implementation='sdpa')
        self.model = PeftModel.from_pretrained(base, adapter, adapter_name=first_name, is_trainable=False, local_files_only=True)
        for name, folder in self.adapter_paths.items():
            if name != first_name:
                self.model.load_adapter(folder, adapter_name=name, is_trainable=False, local_files_only=True)
        self.model.to(device)
        self.model.set_adapter(first_name)
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = True
        self.info = dict(base_model=local['model_id'], base_revision=self.base_revision,
                         adapters={name: str(folder) for name, folder in self.adapter_paths.items()}, device=device, dtype=str(self.dtype),
                         adapter_parameters=sum(p.numel() for name, p in self.model.named_parameters() if 'lora_' in name),
                         trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        print('Ready:', json.dumps(self.info), flush=True)

    def prompt(self, question, passages):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Enter a question')
        if not isinstance(passages, list) or any(not isinstance(p, str) for p in passages):
            raise ValueError('Passages must be a list of strings')
        # Identical shared task instructions and non-thinking chat template to training.
        raw = build_prompt(question.strip(), passages)
        return self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': raw}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)

    def _sync(self):
        import torch
        if self.device == 'cuda':
            torch.cuda.synchronize()
        elif self.device == 'mps':
            torch.mps.synchronize()

    def compare(self, question, passages, *, gold_answer=None, is_answerable=None,
                max_new_tokens=None, progress=None, models=None):
        conditions = {'Baseline': None, **{key: key for key in self.adapter_paths}}
        selected = list(conditions) if models is None else models
        if (not isinstance(selected, (list, tuple)) or not selected
                or any(label not in conditions for label in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError('Models must be a non-empty list of unique catalog keys: ' + ', '.join(conditions))
        import torch
        from transformers import GenerationConfig
        text = self.prompt(question, passages)
        inputs = self.tokenizer(text, return_tensors='pt', add_special_tokens=False)
        prompt_tokens = inputs['input_ids'].shape[1]
        if prompt_tokens > self.max_prompt_tokens:
            raise ValueError(f'Prompt has {prompt_tokens} tokens; limit is {self.max_prompt_tokens}. '
                             'Shorten the passages; no evidence has been silently truncated.')
        inputs = inputs.to(self.device)
        budget = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        if budget < 1:
            raise ValueError('Completion budget must be positive')
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        generation = GenerationConfig(max_new_tokens=budget, do_sample=False, use_cache=True,
                                      eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id)
        rows = {}
        with torch.inference_mode():
            for label in selected:
                adapter_name = conditions[label]
                if progress:
                    progress(f'Generating {label} response on {self.device}…')
                # No merging: disabling the zero-bias LoRA adapters recovers the unchanged base.
                previous_adapter = self.model.active_adapter
                try:
                    if adapter_name is not None:
                        self.model.set_adapter(adapter_name)
                    self.model.eval()
                    self.model.requires_grad_(False)
                    with nullcontext() if adapter_name is not None else self.model.disable_adapter():
                        self._sync()
                        start = time.monotonic()
                        ids = self.model.generate(**inputs, generation_config=generation,
                            use_model_defaults=False, do_sample=False)[0, prompt_tokens:].tolist()
                        self._sync()
                        elapsed = time.monotonic() - start
                finally:
                    # PEFT 0.16 re-enables LoRA gradients when leaving disable_adapter.
                    # Restore inference-only state even if generation raises.
                    self.model.set_adapter(previous_adapter)
                    self.model.requires_grad_(False)
                raw = self.tokenizer.decode(ids, skip_special_tokens=True)
                parsed = parse_response(raw)
                grounded = (all(q.strip() and any(q.strip() in p for p in passages)
                                for q in parsed.quoted_evidence) if parsed.path == 'evidence' else None)
                rows[label] = dict(raw_response=raw, answer=parsed.answer, path=parsed.path,
                    format_valid=parsed.format_valid, quoted_evidence=parsed.quoted_evidence,
                    quotes_verbatim=grounded, completion_tokens=len(ids), elapsed_s=elapsed,
                    truncated=not any(token in eos_ids for token in ids) and len(ids) >= budget,
                    exact_match=(exact_match(parsed.answer, gold_answer)
                                 if gold_answer is not None and is_answerable is True else None),
                    correct_fallback=(parsed.path == 'llm' if is_answerable is False else None))
        return dict(question=question, passages=passages, prompt_tokens=prompt_tokens,
                    max_new_tokens=budget, gold_answer=gold_answer, is_answerable=is_answerable,
                    results=rows, device=self.device, dtype=str(self.dtype), base_revision=self.base_revision,
                    adapters={name: str(path) for name, path in self.adapter_paths.items()})
