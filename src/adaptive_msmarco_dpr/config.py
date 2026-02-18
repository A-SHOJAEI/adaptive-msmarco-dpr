from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "adaptive-msmarco-dpr",
        "baseline_description": "BM25 over full corpus evaluated on the same dev queries/qrels.",
        "ablation_description": "Static negatives only (single pre-mined negative set; no refresh).",
    },
    "paths": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "artifacts_dir": "artifacts",
    },
    "data": {
        "source": "synthetic",
        "extract_archives": True,
        "force_download": False,
        "max_train_triples": 250000,
        "urls": [],
        "checksums": {},
        "synthetic": {
            "num_passages": 200,
            "num_train_queries": 120,
            "num_dev_queries": 40,
            "negatives_per_query": 10,
        },
    },
    "model": {
        "encoder_type": "hash",
        "embedding_dim": 256,
        "vocab_size": 50000,
        "max_length": 256,
        "dropout": 0.1,
        "hf_model_name": "sentence-transformers/all-MiniLM-L6-v2",
    },
    "training": {
        "seed": 42,
        "deterministic": True,
        "device": "cuda",
        "num_steps": 1000,
        "batch_size": 64,
        "learning_rate": 2.0e-4,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "log_every": 50,
        "refresh_every_steps": 200,
        "negative_pool_size": 200,
        "max_passages_for_training": 30000,
        "temperature": 0.05,
        "curriculum": {
            "start_rank": 80,
            "end_rank": 10,
            "margin": 0.05,
        },
        "runs": [
            {"name": "adaptive_hard_negatives", "mode": "adaptive"},
            {"name": "static_negatives_only", "mode": "static"},
        ],
    },
    "evaluation": {
        "top_k": 100,
        "bootstrap_resamples": 10000,
        "metrics_k": {"mrr": 10, "ndcg": 10, "recall": [50, 100]},
    },
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path) -> Dict[str, Any]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    cfg = deepcopy(DEFAULT_CONFIG)
    _deep_update(cfg, user_cfg)

    root = Path.cwd()
    path_cfg = cfg["paths"]
    for key in ("raw_dir", "processed_dir", "artifacts_dir"):
        path_cfg[key] = str((root / path_cfg[key]).resolve())

    cfg["_meta"] = {
        "config_path": str(config_path.resolve()),
        "loaded_from": str(root),
    }
    return cfg
