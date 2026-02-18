from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch

from adaptive_msmarco_dpr.evaluation.bm25 import BM25Retriever
from adaptive_msmarco_dpr.evaluation.bootstrap import paired_bootstrap_test
from adaptive_msmarco_dpr.evaluation.metrics import compute_metrics
from adaptive_msmarco_dpr.evaluation.report import render_report
from adaptive_msmarco_dpr.models.encoder import BiEncoder
from adaptive_msmarco_dpr.training.miner import encode_text_lookup
from adaptive_msmarco_dpr.utils.io import ensure_dir, iter_jsonl, read_tsv, write_json
from adaptive_msmarco_dpr.utils.repro import choose_device

LOGGER = logging.getLogger(__name__)


def _load_passages(path: Path, max_passages: int = 0) -> Dict[str, str]:
    passages: Dict[str, str] = {}
    for row in iter_jsonl(path):
        passages[str(row["passage_id"])] = str(row["text"])
        if max_passages > 0 and len(passages) >= max_passages:
            break
    return passages


def _load_queries(path: Path) -> Dict[str, str]:
    return {str(row["query_id"]): str(row["text"]) for row in iter_jsonl(path)}


def _load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    for cols in read_tsv(path):
        if len(cols) < 3:
            continue
        qid, pid, rel = cols[0], cols[1], int(cols[2])
        qrels.setdefault(qid, {})[pid] = rel
    return qrels


def _efficiency_stats(latency_ms: Dict[str, float]) -> Dict[str, float]:
    vals = np.array(list(latency_ms.values()), dtype=np.float64)
    if vals.size == 0:
        return {"queries_per_sec": 0.0, "p95_latency_ms": 0.0}

    total_sec = float(vals.sum() / 1000.0)
    qps = (len(vals) / total_sec) if total_sec > 0 else 0.0
    p95 = float(np.percentile(vals, 95))
    return {"queries_per_sec": qps, "p95_latency_ms": p95}


def _dense_retrieve(
    model: BiEncoder,
    device: torch.device,
    passages: Dict[str, str],
    queries: Dict[str, str],
    top_k: int,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, float]]:
    pids = list(passages.keys())
    vectors = encode_text_lookup(model=model, ids=pids, text_lookup=passages, device=device, batch_size=128)
    if vectors.shape[0] == 0:
        raise RuntimeError("No passages available for dense retrieval")

    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    run: Dict[str, List[Tuple[str, float]]] = {}
    latency_ms: Dict[str, float] = {}

    k = min(max(1, top_k), len(pids))

    model.eval()
    with torch.no_grad():
        for qid, query_text in queries.items():
            start = time.perf_counter()
            q_emb = model.encode_texts([query_text], device=device).detach().cpu().numpy().astype("float32")
            faiss.normalize_L2(q_emb)
            scores, indices = index.search(q_emb, k)
            ranked = [(pids[idx], float(scores[0][rank])) for rank, idx in enumerate(indices[0])]
            run[qid] = ranked
            latency_ms[qid] = (time.perf_counter() - start) * 1000.0

    return run, latency_ms


def evaluate(config: Dict) -> Dict:
    processed = Path(config["paths"]["processed_dir"])
    artifacts = ensure_dir(config["paths"]["artifacts_dir"])

    eval_cfg = config["evaluation"]
    top_k = int(eval_cfg.get("top_k", 100))
    resamples = int(eval_cfg.get("bootstrap_resamples", 10000))
    max_passages = int(eval_cfg.get("max_passages", 0))

    metrics_k = eval_cfg.get("metrics_k", {})
    mrr_k = int(metrics_k.get("mrr", 10))
    ndcg_k = int(metrics_k.get("ndcg", 10))
    recall_ks = [int(k) for k in metrics_k.get("recall", [50, 100])]

    passages = _load_passages(processed / "passages.jsonl", max_passages=max_passages)
    queries = _load_queries(processed / "dev_queries.jsonl")
    qrels = _load_qrels(processed / "dev_qrels.tsv")

    # Keep only qrels over available passages.
    qrels = {
        qid: {pid: rel for pid, rel in rels.items() if pid in passages}
        for qid, rels in qrels.items()
    }
    queries = {qid: text for qid, text in queries.items() if qid in qrels}

    if not passages or not queries:
        raise RuntimeError("Evaluation data is empty. Run data preparation first.")

    systems: Dict[str, Dict] = {}

    bm25 = BM25Retriever(passages)
    bm25_run, bm25_latency = bm25.search(queries=queries, top_k=top_k)
    bm25_metrics = compute_metrics(
        run=bm25_run,
        qrels=qrels,
        mrr_k=mrr_k,
        ndcg_k=ndcg_k,
        recall_ks=recall_ks,
    )
    systems["bm25_baseline"] = {
        "metrics": {k: v for k, v in bm25_metrics.items() if k != "per_query"},
        "efficiency": _efficiency_stats(bm25_latency),
    }

    device = choose_device(str(config["training"].get("device", "cuda")))

    for run_cfg in config["training"].get("runs", []):
        run_name = str(run_cfg["name"])
        checkpoint_path = Path(artifacts) / "checkpoints" / f"{run_name}.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint missing for run={run_name}: {checkpoint_path}. Run training first."
            )

        ckpt = torch.load(checkpoint_path, map_location=device)
        model_cfg = ckpt.get("model_config", config["model"])
        model = BiEncoder(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        run, latency = _dense_retrieve(
            model=model,
            device=device,
            passages=passages,
            queries=queries,
            top_k=top_k,
        )
        metrics = compute_metrics(
            run=run,
            qrels=qrels,
            mrr_k=mrr_k,
            ndcg_k=ndcg_k,
            recall_ks=recall_ks,
        )
        systems[run_name] = {
            "metrics": {k: v for k, v in metrics.items() if k != "per_query"},
            "efficiency": _efficiency_stats(latency),
            "mode": run_cfg.get("mode", "unknown"),
            "per_query": metrics["per_query"],
        }

    adaptive_name = None
    static_name = None
    for run_cfg in config["training"].get("runs", []):
        mode = str(run_cfg.get("mode", "")).lower()
        if mode == "adaptive":
            adaptive_name = str(run_cfg["name"])
        if mode == "static":
            static_name = str(run_cfg["name"])

    significance: Dict[str, Dict] = {}
    if adaptive_name and adaptive_name in systems:
        adaptive_per_q = systems[adaptive_name]["per_query"][f"mrr@{mrr_k}"]
        bm25_per_q = bm25_metrics["per_query"][f"mrr@{mrr_k}"]
        significance[f"adaptive_vs_bm25_mrr@{mrr_k}"] = paired_bootstrap_test(
            adaptive_per_q,
            bm25_per_q,
            resamples=resamples,
            seed=int(config["training"]["seed"]),
        )

    if adaptive_name and static_name and adaptive_name in systems and static_name in systems:
        adaptive_per_q = systems[adaptive_name]["per_query"][f"mrr@{mrr_k}"]
        static_per_q = systems[static_name]["per_query"][f"mrr@{mrr_k}"]
        significance[f"adaptive_vs_static_mrr@{mrr_k}"] = paired_bootstrap_test(
            adaptive_per_q,
            static_per_q,
            resamples=resamples,
            seed=int(config["training"]["seed"]) + 1,
        )

    for payload in systems.values():
        payload.pop("per_query", None)

    results = {
        "study": {
            "baseline": config["project"]["baseline_description"],
            "ablation": config["project"]["ablation_description"],
        },
        "config": {
            "config_path": config["_meta"]["config_path"],
            "data_source": config["data"].get("source"),
            "top_k": top_k,
            "bootstrap_resamples": resamples,
            "seed": config["training"]["seed"],
        },
        "systems": systems,
        "significance": significance,
    }

    results_path = Path(artifacts) / "results.json"
    report_path = Path(artifacts) / "report.md"

    write_json(results_path, results)
    render_report(results=results, output_path=report_path)

    LOGGER.info("Wrote %s and %s", results_path, report_path)
    return results
