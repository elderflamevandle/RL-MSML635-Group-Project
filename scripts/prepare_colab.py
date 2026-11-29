"""Disjoint HotpotQA retrieval splits matching the server construction.

Dense top-5 retrieval and deterministic distractor swaps are the default.
The old compact oracle contexts remain available as an explicit control.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.hotpot import _hotpot_row_to_sample
from src.prompts.templates import build_prompt


def convert_rows(rows) -> list[dict]:
    converted = []
    for i, row in enumerate(rows):
        sample = _hotpot_row_to_sample(row)
        # Compact supporting sentences keep the small Colab run affordable.
        gold = list(dict.fromkeys(sample.gold_evidence))
        distractors = [p for p in sample.distractor_passages
                       if sample.gold_answer.casefold() not in p.casefold()][:2]
        if not gold or not distractors:
            continue
        answerable = len(converted) % 2 == 0
        sample = replace(sample, gold_passages=gold,
                         distractor_passages=distractors,
                         retrieved_passages=(gold + distractors if answerable else distractors),
                         is_answerable=answerable)
        converted.append({**asdict(sample), "prompt": build_prompt(
            sample.question, sample.retrieved_passages)})
    if {r["is_answerable"] for r in converted} != {True, False}:
        raise ValueError("Need at least two usable examples to cover both answerability classes")
    return converted


def main():
    ap = argparse.ArgumentParser(description="Prepare original-style retrieved contexts or an explicit oracle control")
    ap.add_argument("--train-size", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--retriever", choices=["dense", "bm25", "oracle"], default="dense")
    ap.add_argument("--dense-device", default="cuda")
    ap.add_argument("--dense-batch", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("data/cache/colab"))
    args = ap.parse_args()
    if min(args.train_size, args.val_size) < 2:
        ap.error("split sizes must be at least 2")
    from datasets import load_dataset
    from src.training.colab_support import event, file_hash, write_json
    from src.data.balanced_split import build_balanced_split
    from src.data.retrievers import BM25Retriever, DenseRetriever
    from scripts.build_retrieval import all_passages, distractor_swap
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"retriever": args.retriever, "top_k": 5, "splits": {}}
    ids = {}
    for name, split, count in [("train", "train", args.train_size),
                                ("val", "validation", args.val_size)]:
        event("download dataset", split=split, requested=count, retriever=args.retriever)
        raw = list(load_dataset("hotpot_qa", "distractor", split=f"{split}[:{count}]"))
        if args.retriever == "oracle":
            rows = convert_rows(raw)
        else:
            samples = [_hotpot_row_to_sample(row) for row in raw]
            corpus = all_passages(samples)
            event("build retrieval index", split=name, passages=len(corpus),
                  device=args.dense_device if args.retriever == "dense" else "cpu")
            retriever = (DenseRetriever(corpus, device=args.dense_device, batch_size=args.dense_batch)
                         if args.retriever == "dense" else BM25Retriever(corpus))
            completed = 0
            def retrieve(question, k):
                nonlocal completed
                result = retriever.retrieve(question, k)
                completed += 1
                if completed % 25 == 0 or completed == len(samples):
                    event("retrieve", split=name, completed=completed, total=len(samples))
                return result
            samples = build_balanced_split(samples, retrieve, k=5)
            samples = distractor_swap(samples, corpus, k=5, seed=0)
            rows = [{**asdict(sample), "prompt": build_prompt(sample.question, sample.retrieved_passages)}
                    for sample in samples]
            del retriever
            import gc
            gc.collect()
            if args.dense_device.startswith("cuda"):
                import torch
                torch.cuda.empty_cache()
        n_ans = sum(row["is_answerable"] for row in rows)
        if not rows or not 0.1 < n_ans / len(rows) < 0.95:
            raise ValueError(f"Suspicious class balance for {name}: {n_ans}/{len(rows)}")
        ids[name] = {row["sample_id"] for row in rows}
        dest = args.out / f"{name}.jsonl"
        dest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][name] = {"requested": count, "n": len(rows), "answerable": n_ans,
                                    "unanswerable": len(rows) - n_ans, "sha256": file_hash(dest)}
        event("split saved", file=dest, **manifest["splits"][name])
    if ids["train"] & ids["val"]:
        raise ValueError("Train/validation IDs overlap")
    write_json(args.out / "manifest.json", manifest)
    event("data preparation complete", **manifest)


if __name__ == "__main__":
    main()
