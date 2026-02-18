from __future__ import annotations

import logging
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import faiss
import numpy as np
import torch

from adaptive_msmarco_dpr.models.encoder import BiEncoder

LOGGER = logging.getLogger(__name__)


def _batch(items: Sequence[str], batch_size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def encode_text_lookup(
    model: BiEncoder,
    ids: Sequence[str],
    text_lookup: Dict[str, str],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    vectors: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for chunk_ids in _batch(ids, batch_size):
            texts = [text_lookup[i] for i in chunk_ids]
            emb = model.encode_texts(texts, device=device)
            vectors.append(emb.detach().cpu().numpy().astype("float32"))
    if not vectors:
        return np.zeros((0, 1), dtype="float32")
    return np.vstack(vectors)


def mine_hard_negatives(
    model: BiEncoder,
    train_queries: Dict[str, str],
    positive_ids: Dict[str, List[str]],
    passage_lookup: Dict[str, str],
    device: torch.device,
    pool_size: int,
    target_rank: int,
    margin: float,
    rng: random.Random,
    max_passages: int | None = None,
) -> Dict[str, List[str]]:
    passage_ids = list(passage_lookup.keys())
    if max_passages is not None and max_passages > 0 and len(passage_ids) > max_passages:
        sampled = rng.sample(passage_ids, max_passages)
        # Ensure positives remain searchable.
        required = {pid for pids in positive_ids.values() for pid in pids}
        passage_ids = sorted(set(sampled).union(required))

    vectors = encode_text_lookup(
        model=model,
        ids=passage_ids,
        text_lookup=passage_lookup,
        device=device,
        batch_size=256,
    )
    if vectors.shape[0] == 0:
        raise RuntimeError("Cannot mine negatives from an empty passage set")

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(vectors)
    index.add(vectors)

    qids = list(train_queries.keys())
    q_vectors = encode_text_lookup(
        model=model,
        ids=qids,
        text_lookup=train_queries,
        device=device,
        batch_size=256,
    )
    faiss.normalize_L2(q_vectors)

    pos_first_ids = [positive_ids[qid][0] for qid in qids]
    pos_texts = [passage_lookup[pid] for pid in pos_first_ids]
    with torch.no_grad():
        pos_scores = []
        for q_chunk, p_chunk in zip(_batch(qids, 256), _batch(pos_texts, 256)):
            q_emb = model.encode_texts([train_queries[q] for q in q_chunk], device=device)
            p_emb = model.encode_texts(list(p_chunk), device=device)
            chunk_scores = (q_emb * p_emb).sum(dim=1).detach().cpu().numpy().tolist()
            pos_scores.extend(chunk_scores)

    k = min(max(pool_size, target_rank + 10), len(passage_ids))
    scores, indices = index.search(q_vectors, k)

    negatives: Dict[str, List[str]] = {}
    fallback_ids = passage_ids

    for i, qid in enumerate(qids):
        pos_set = set(positive_ids[qid])
        filtered: List[str] = []
        for rank, idx in enumerate(indices[i]):
            pid = passage_ids[idx]
            if pid in pos_set:
                continue
            score = float(scores[i][rank])
            if score >= (pos_scores[i] - margin):
                continue
            filtered.append(pid)

        if not filtered:
            random_candidate = rng.choice(fallback_ids)
            while random_candidate in pos_set:
                random_candidate = rng.choice(fallback_ids)
            negatives[qid] = [random_candidate]
            continue

        chosen_idx = min(max(target_rank - 1, 0), len(filtered) - 1)
        negatives[qid] = [filtered[chosen_idx]]

    LOGGER.info("Mined negatives for %d queries (target_rank=%d)", len(negatives), target_rank)
    return negatives
