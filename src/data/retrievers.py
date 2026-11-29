"""BM25 and dense retrievers. Both expose the same `retrieve(query, k)` interface."""
import re
import time
from typing import Protocol
import numpy as np
from rank_bm25 import BM25Okapi

class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[str]: ...

_TOKEN_RE = re.compile(r"\w+")

def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())

class BM25Retriever:
    def __init__(self, corpus: list[str]):
        self.corpus = corpus
        self._bm25 = BM25Okapi([_tokenize(c) for c in corpus])

    def retrieve(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(_tokenize(query))
        scores = np.nan_to_num(scores, nan=-np.inf)
        idx = np.argsort(-scores, kind="stable")[:k]
        return [self.corpus[i] for i in idx]

class DenseRetriever:
    def __init__(
        self,
        corpus: list[str],
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str | None = None,
        batch_size: int = 32,
    ):
        started = time.monotonic()
        print(f"[dense] Importing sentence-transformers; requested device={device}", flush=True)
        from sentence_transformers import SentenceTransformer
        self.corpus = corpus
        print(f"[dense] Loading {model_name} (downloads may occur on first use)", flush=True)
        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        print(f"[dense] Model loaded in {time.monotonic() - started:.1f}s; "
              f"actual device={self._model.device}; "
              f"embedding {len(corpus)} passages in batches of {batch_size}", flush=True)
        self._embs = self._model.encode(
            corpus,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
        )
        print(f"[dense] Passage embeddings ready; shape={self._embs.shape}; "
              f"total elapsed={time.monotonic() - started:.1f}s", flush=True)

    def retrieve(self, query: str, k: int) -> list[str]:
        q_emb = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )[0]
        sims = self._embs @ q_emb
        sims = np.nan_to_num(sims, nan=-np.inf)
        idx = np.argsort(-sims, kind="stable")[:k]
        return [self.corpus[i] for i in idx]
