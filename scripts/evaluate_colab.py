"""Evaluate a base model or PEFT adapter using the Colab training prompt protocol."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.training.colab_support import evaluate_model, file_hash, load_samples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--split', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--max-prompt-length', type=int, default=2048)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    samples, prompts, dropped = load_samples(args.split, tokenizer, args.max_prompt_length)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=(torch.bfloat16 if args.device == 'cuda' and torch.cuda.is_bf16_supported()
                                      else torch.float16 if args.device == 'cuda' else torch.float32),
        attn_implementation='sdpa').to(args.device)
    evaluate_model(model, tokenizer, samples, prompts, args.output, args.max_new_tokens,
                   checkpoint=args.checkpoint, inference_dtype=str(model.dtype), split_sha256=file_hash(args.split),
                   dropped_sample_ids=dropped, prompt_protocol='chat_non_thinking_v1',
                   max_prompt_length=args.max_prompt_length, max_new_tokens=args.max_new_tokens)
    from src.training.colab_plots import plot_baseline
    plot_baseline(args.output)



if __name__ == '__main__':
    main()
