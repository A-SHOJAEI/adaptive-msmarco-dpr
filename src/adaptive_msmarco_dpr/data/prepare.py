"""Download and prepare MS MARCO passage ranking data.

Supports two data sources controlled by config['data']['source']:
  - 'msmarco': Downloads real MS MARCO passage ranking files from the
    official Microsoft URLs, extracts them, and converts to the
    normalised format expected by training and evaluation.
  - 'synthetic': Generates a small deterministic toy dataset for
    smoke-testing the pipeline without network access.

Normalised output files (written to config['paths']['processed_dir']):
  - passages.jsonl       : {"passage_id": str, "text": str}
  - train_queries.jsonl   : {"query_id": str, "text": str}
  - dev_queries.jsonl     : {"query_id": str, "text": str}
  - train_pairs.tsv       : qid<TAB>pid  (positive pairs for training)
  - dev_qrels.tsv         : qid<TAB>pid<TAB>rel
  - dataset_meta.json     : provenance metadata
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, List

import requests
from tqdm import tqdm

from adaptive_msmarco_dpr.utils.io import ensure_dir, write_json, write_jsonl

LOGGER = logging.getLogger(__name__)

# ── MS MARCO official files ────────────────────────────────────────────
_MSMARCO_FILES = {
    "collection": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz",
    "queries": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz",
    "triples_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz",
    "qrels_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
    "top1000_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz",
}


# ── Download helpers ───────────────────────────────────────────────────
def _download(url: str, dest: Path, force: bool = False) -> Path:
    """Download *url* to *dest* with a progress bar.  Skips if already present."""
    if dest.exists() and not force:
        LOGGER.info("Already downloaded: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with dest.open("wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as bar:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            fh.write(chunk)
            bar.update(len(chunk))
    return dest


def _extract_tar(archive: Path, dest_dir: Path) -> None:
    """Extract a .tar.gz archive into *dest_dir*."""
    LOGGER.info("Extracting %s -> %s", archive.name, dest_dir)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dest_dir)


def _find_extracted(raw_dir: Path, name_part: str) -> Path:
    """Find an extracted file whose name contains *name_part*."""
    candidates = list(raw_dir.rglob(f"*{name_part}*"))
    # Filter out archive files themselves
    candidates = [c for c in candidates if c.is_file() and not c.name.endswith((".tar.gz", ".gz"))]
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find extracted file matching '*{name_part}*' under {raw_dir}"
        )
    # Prefer the shortest path (least nested)
    return sorted(candidates, key=lambda p: len(str(p)))[0]


# ── MS MARCO preparation ──────────────────────────────────────────────
def _prepare_msmarco(config: Dict[str, Any]) -> None:
    data_cfg = config["data"]
    raw_dir = ensure_dir(config["paths"]["raw_dir"])
    processed_dir = ensure_dir(config["paths"]["processed_dir"])
    force = bool(data_cfg.get("force_download", False))
    extract = bool(data_cfg.get("extract_archives", True))
    max_triples = int(data_cfg.get("max_train_triples", 300_000))

    # 1. Download -------------------------------------------------------
    downloaded: Dict[str, Path] = {}
    for key, url in _MSMARCO_FILES.items():
        fname = url.rsplit("/", 1)[-1]
        dest = raw_dir / fname
        _download(url, dest, force=force)
        downloaded[key] = dest

    # 2. Extract archives -----------------------------------------------
    if extract:
        for key in ("collection", "queries", "triples_train", "top1000_dev"):
            arc = downloaded[key]
            if arc.name.endswith(".tar.gz"):
                _extract_tar(arc, raw_dir)

    # 3. Convert collection -> passages.jsonl ---------------------------
    collection_path = _find_extracted(raw_dir, "collection.tsv")
    passages_out = processed_dir / "passages.jsonl"
    n_passages = 0
    LOGGER.info("Converting collection: %s", collection_path)
    with collection_path.open("r", encoding="utf-8") as fin, passages_out.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue
            pid, text = parts
            fout.write(json.dumps({"passage_id": pid, "text": text}) + "\n")
            n_passages += 1
    LOGGER.info("Wrote %d passages to %s", n_passages, passages_out)

    # 4. Convert queries -> train_queries.jsonl + dev_queries.jsonl -----
    queries_path = _find_extracted(raw_dir, "queries.train.tsv")
    dev_queries_path = _find_extracted(raw_dir, "queries.dev")
    # Find the small dev queries variant if available
    try:
        dev_queries_path = _find_extracted(raw_dir, "queries.dev.small.tsv")
    except FileNotFoundError:
        dev_queries_path = _find_extracted(raw_dir, "queries.dev.tsv")

    def _convert_queries(src: Path, dst: Path) -> int:
        count = 0
        with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
            for line in fin:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) < 2:
                    continue
                qid, text = parts
                fout.write(json.dumps({"query_id": qid, "text": text}) + "\n")
                count += 1
        return count

    n_train_q = _convert_queries(queries_path, processed_dir / "train_queries.jsonl")
    n_dev_q = _convert_queries(dev_queries_path, processed_dir / "dev_queries.jsonl")
    LOGGER.info("Train queries: %d,  Dev queries: %d", n_train_q, n_dev_q)

    # 5. Convert triples -> train_pairs.tsv -----------------------------
    triples_path = _find_extracted(raw_dir, "triples.train.small.tsv")
    pairs_out = processed_dir / "train_pairs.tsv"
    seen_pairs: set = set()
    n_pairs = 0
    LOGGER.info("Extracting positive pairs from triples (max %d)", max_triples)
    with triples_path.open("r", encoding="utf-8") as fin, pairs_out.open(
        "w", encoding="utf-8"
    ) as fout:
        for i, line in enumerate(fin):
            if max_triples > 0 and i >= max_triples:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            qid, pos_pid = parts[0], parts[1]
            pair_key = (qid, pos_pid)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            fout.write(f"{qid}\t{pos_pid}\n")
            n_pairs += 1
    LOGGER.info("Wrote %d unique training pairs to %s", n_pairs, pairs_out)

    # 6. Copy dev qrels -------------------------------------------------
    qrels_src = downloaded["qrels_dev"]
    qrels_dst = processed_dir / "dev_qrels.tsv"
    # MS MARCO qrels format is: qid 0 pid 1 -- convert to qid\tpid\trel
    n_qrels = 0
    with qrels_src.open("r", encoding="utf-8") as fin, qrels_dst.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            parts = line.strip().split()
            if len(parts) == 4:
                # TREC-style: qid 0 pid relevance
                qid, _, pid, rel = parts
            elif len(parts) >= 2:
                qid, pid = parts[0], parts[1]
                rel = parts[2] if len(parts) > 2 else "1"
            else:
                continue
            fout.write(f"{qid}\t{pid}\t{rel}\n")
            n_qrels += 1
    LOGGER.info("Wrote %d dev qrels to %s", n_qrels, qrels_dst)

    # 7. Metadata -------------------------------------------------------
    write_json(
        processed_dir / "dataset_meta.json",
        {
            "source": "msmarco",
            "n_passages": n_passages,
            "n_train_queries": n_train_q,
            "n_dev_queries": n_dev_q,
            "n_train_pairs": n_pairs,
            "n_dev_qrels": n_qrels,
            "max_train_triples": max_triples,
        },
    )
    LOGGER.info("MS MARCO data preparation complete.")


# ── Synthetic data (smoke tests only) ─────────────────────────────────
_TOPICS = [
    ("astronomy", "Stars form in molecular clouds through gravitational collapse."),
    ("biology", "Mitochondria are the powerhouse of the cell producing ATP."),
    ("history", "The Roman Empire fell due to internal strife and external invasions."),
    ("computing", "Hash tables provide average O(1) lookup time for key-value pairs."),
    ("medicine", "Antibiotics target bacterial cell walls but are ineffective against viruses."),
]


def _prepare_synthetic(config: Dict[str, Any]) -> None:
    syn_cfg = config["data"].get("synthetic", {})
    processed_dir = ensure_dir(config["paths"]["processed_dir"])
    seed = int(config["training"]["seed"])
    rng = random.Random(seed)

    n_passages = int(syn_cfg.get("num_passages", 200))
    n_train = int(syn_cfg.get("num_train_queries", 120))
    n_dev = int(syn_cfg.get("num_dev_queries", 40))

    passages: List[Dict] = []
    for i in range(n_passages):
        topic_name, base_text = _TOPICS[i % len(_TOPICS)]
        passages.append(
            {
                "passage_id": str(i),
                "text": f"{base_text} Passage variant {i} about {topic_name}.",
            }
        )

    all_queries: List[Dict] = []
    pairs: List[str] = []
    qrels: List[str] = []

    for q in range(n_train + n_dev):
        topic_name, _ = _TOPICS[q % len(_TOPICS)]
        qid = str(1000 + q)
        text = f"What is important about {topic_name} topic {q}?"
        all_queries.append({"query_id": qid, "text": text})

        pos_pid = str(q % n_passages)
        if q < n_train:
            pairs.append(f"{qid}\t{pos_pid}")
        else:
            qrels.append(f"{qid}\t{pos_pid}\t1")

    rng.shuffle(all_queries)
    train_queries = [q for q in all_queries if int(q["query_id"]) - 1000 < n_train]
    dev_queries = [q for q in all_queries if int(q["query_id"]) - 1000 >= n_train]

    write_jsonl(processed_dir / "passages.jsonl", passages)
    write_jsonl(processed_dir / "train_queries.jsonl", train_queries)
    write_jsonl(processed_dir / "dev_queries.jsonl", dev_queries)

    (processed_dir / "train_pairs.tsv").write_text("\n".join(pairs) + "\n", encoding="utf-8")
    (processed_dir / "dev_qrels.tsv").write_text("\n".join(qrels) + "\n", encoding="utf-8")

    write_json(
        processed_dir / "dataset_meta.json",
        {
            "source": "synthetic",
            "n_passages": n_passages,
            "n_train_queries": n_train,
            "n_dev_queries": n_dev,
            "seed": seed,
        },
    )
    LOGGER.info("Synthetic data preparation complete (%d passages, %d+%d queries).", n_passages, n_train, n_dev)


# ── Public entry point ────────────────────────────────────────────────
def prepare_data(config: Dict[str, Any]) -> None:
    """Prepare data according to config['data']['source']."""
    source = str(config["data"].get("source", "synthetic")).lower()
    if source == "msmarco":
        _prepare_msmarco(config)
    elif source == "synthetic":
        _prepare_synthetic(config)
    else:
        raise ValueError(f"Unknown data source: {source!r}. Expected 'msmarco' or 'synthetic'.")
