from __future__ import annotations

import math
from typing import Dict, List, Tuple

Run = Dict[str, List[Tuple[str, float]]]
Qrels = Dict[str, Dict[str, int]]


def _per_query_mrr(run: Run, qrels: Qrels, k: int) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for qid, docs in run.items():
        rels = qrels.get(qid, {})
        value = 0.0
        for rank, (doc_id, _score) in enumerate(docs[:k], start=1):
            if rels.get(doc_id, 0) > 0:
                value = 1.0 / rank
                break
        scores[qid] = value
    return scores


def _per_query_recall(run: Run, qrels: Qrels, k: int) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for qid, docs in run.items():
        rels = qrels.get(qid, {})
        positives = [doc_id for doc_id, rel in rels.items() if rel > 0]
        if not positives:
            scores[qid] = 0.0
            continue
        retrieved = set(doc_id for doc_id, _score in docs[:k])
        hits = sum(1 for pid in positives if pid in retrieved)
        scores[qid] = hits / len(positives)
    return scores


def _dcg(relevances: List[int]) -> float:
    value = 0.0
    for idx, rel in enumerate(relevances, start=1):
        value += (2**rel - 1) / math.log2(idx + 1)
    return value


def _per_query_ndcg(run: Run, qrels: Qrels, k: int) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for qid, docs in run.items():
        rels = qrels.get(qid, {})
        actual = [int(rels.get(doc_id, 0)) for doc_id, _score in docs[:k]]
        ideal = sorted([int(r) for r in rels.values() if r > 0], reverse=True)[:k]
        if not ideal:
            scores[qid] = 0.0
            continue
        denom = _dcg(ideal)
        scores[qid] = (_dcg(actual) / denom) if denom > 0 else 0.0
    return scores


def aggregate(values: Dict[str, float]) -> float:
    if not values:
        return 0.0
    return sum(values.values()) / len(values)


def compute_metrics(run: Run, qrels: Qrels, mrr_k: int, ndcg_k: int, recall_ks: List[int]) -> Dict:
    mrr = _per_query_mrr(run, qrels, mrr_k)
    ndcg = _per_query_ndcg(run, qrels, ndcg_k)

    recalls = {f"recall@{k}": _per_query_recall(run, qrels, k) for k in recall_ks}

    result = {
        f"mrr@{mrr_k}": aggregate(mrr),
        f"ndcg@{ndcg_k}": aggregate(ndcg),
    }
    for key, values in recalls.items():
        result[key] = aggregate(values)

    result["per_query"] = {
        f"mrr@{mrr_k}": mrr,
        f"ndcg@{ndcg_k}": ndcg,
        **recalls,
    }
    return result
