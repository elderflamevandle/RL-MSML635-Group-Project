"""DAPO soft overlong punishment.

The DAPO paper adds a length-aware penalty so a response that runs past the
completion budget is discouraged gradually instead of being scored as though its
truncated text were a finished answer:

    penalty(L) = 0                                   L <= Lmax - Lbuf
                 ((Lmax - Lbuf) - L) / Lbuf          Lmax - Lbuf < L < Lmax
                 -1                                  L >= Lmax

where ``L`` is the completion length in tokens, ``Lmax`` the completion budget and
``Lbuf`` the buffer width. The result is added to the task reward.

This is **off by default** (``overlong_buffer_tokens=0``). Two reasons:

* Turning it on changes the reward function, so a run using it is no longer
  measuring R0 against R0 — it compares R0 to R0-plus-a-length-term. The
  GRPO-vs-DAPO comparison would then confound optimizer and reward.
* On this task it would almost never fire. The 75-step reference run logged
  ``completions/clipped_ratio = 0.0`` at every step with mean completion lengths
  around 22-35 tokens against a 512-token budget.

Overlong *filtering* is separate: it masks truncated completions out of the loss
and leaves rewards alone, so it stays on as DAPO specifies.
"""
from __future__ import annotations


def soft_overlong_penalty(completion_tokens, max_completion_length,
                          buffer_tokens=0, penalty=1.0) -> float:
    """Non-positive length penalty for one completion. 0.0 when disabled."""
    if buffer_tokens <= 0 or penalty <= 0:
        return 0.0
    if max_completion_length <= 0:
        raise ValueError('max_completion_length must be positive')
    if buffer_tokens > max_completion_length:
        raise ValueError('Overlong buffer cannot exceed the completion budget')
    if completion_tokens < 0:
        raise ValueError('Completion length cannot be negative')
    threshold = max_completion_length - buffer_tokens
    if completion_tokens <= threshold:
        return 0.0
    if completion_tokens >= max_completion_length:
        return -float(penalty)
    return float(penalty) * (threshold - completion_tokens) / buffer_tokens


def completion_lengths(completions, completion_ids=None, tokenizer=None):
    """Token length per completion, preferring the ids TRL already produced.

    TRL passes ``completion_ids`` to every reward function, so no re-tokenization is
    needed in the normal path. The tokenizer fallback exists for direct calls and tests.
    """
    if completion_ids is not None:
        if len(completion_ids) != len(completions):
            raise ValueError('Completion/id alignment mismatch')
        return [len(ids) for ids in completion_ids]
    if tokenizer is None:
        raise ValueError('Provide completion_ids or a tokenizer to measure length')
    return [len(tokenizer.encode(text, add_special_tokens=False)) for text in completions]
