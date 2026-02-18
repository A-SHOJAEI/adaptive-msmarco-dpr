from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, passages: Dict[str, str]) -> None:
        self.passage_ids = list(passages.keys())
        self.corpus_tokens = [self._tokenize(passages[pid]) for pid in self.passage_ids]
        self.index = BM25Okapi(self.corpus_tokens)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return text.lower().split()

    def search(self, queries: Dict[str, str], top_k: int) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, float]]:
        run: Dict[str, List[Tuple[str, float]]] = {}
        per_query_latency_ms: Dict[str, float] = {}

        for qid, query in queries.items():
            start = time.perf_counter()
            tokenized = self._tokenize(query)
            scores = self.index.get_scores(tokenized)
            order = np.argsort(scores)[::-1][:top_k]
            ranked = [(self.passage_ids[i], float(scores[i])) for i in order]
            run[qid] = ranked
            per_query_latency_ms[qid] = (time.perf_counter() - start) * 1000

        return run, per_query_latency_ms
