from __future__ import annotations

import hashlib
import logging
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.optim import AdamW

from adaptive_msmarco_dpr.models.encoder import BiEncoder
from adaptive_msmarco_dpr.training.miner import mine_hard_negatives
from adaptive_msmarco_dpr.utils.io import ensure_dir, iter_jsonl, read_tsv, write_json
from adaptive_msmarco_dpr.utils.repro import choose_device, set_global_seed

LOGGER = logging.getLogger(__name__)


def _load_queries(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    for row in iter_jsonl(path):
        data[str(row["query_id"])] = str(row["text"])
    return data


def _load_train_pairs(path: Path) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    for cols in read_tsv(path):
        if len(cols) < 2:
            continue
        qid, pid = cols[0], cols[1]
        mapping.setdefault(qid, []).append(pid)
    return mapping


def _load_training_passages(
    path: Path,
    required_ids: set[str],
    max_passages: int,
    seed: int,
) -> Dict[str, str]:
    rng = random.Random(seed)
    sampled_optional: Dict[str, str] = {}
    passage_lookup: Dict[str, str] = {}
    seen_optional = 0

    for row in iter_jsonl(path):
        pid = str(row["passage_id"])
        text = str(row["text"])

        if pid in required_ids:
            passage_lookup[pid] = text
            continue

        if max_passages <= 0:
            continue

        seen_optional += 1
        if len(sampled_optional) < max_passages:
            sampled_optional[pid] = text
        else:
            # Reservoir sampling to keep memory bounded.
            swap_idx = rng.randint(0, seen_optional - 1)
            if swap_idx < max_passages:
                key_to_drop = list(sampled_optional.keys())[swap_idx]
                del sampled_optional[key_to_drop]
                sampled_optional[pid] = text

    passage_lookup.update(sampled_optional)
    return passage_lookup


def _difficulty_target_rank(curriculum_cfg: Dict, step: int, total_steps: int) -> int:
    start_rank = int(curriculum_cfg.get("start_rank", 80))
    end_rank = int(curriculum_cfg.get("end_rank", 10))
    progress = 0.0 if total_steps <= 1 else min(max((step - 1) / (total_steps - 1), 0.0), 1.0)
    target = int(round(start_rank * (1.0 - progress) + end_rank * progress))
    return max(target, 1)


def train(config: Dict) -> None:
    training_cfg = config["training"]
    seed = int(training_cfg["seed"])
    deterministic = bool(training_cfg.get("deterministic", True))
    set_global_seed(seed=seed, deterministic=deterministic)

    device = choose_device(str(training_cfg.get("device", "cuda")))
    LOGGER.info("Using device: %s", device)

    processed = Path(config["paths"]["processed_dir"])
    artifacts = ensure_dir(config["paths"]["artifacts_dir"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")
    train_dir = ensure_dir(artifacts / "train")

    train_queries = _load_queries(processed / "train_queries.jsonl")
    train_pairs = _load_train_pairs(processed / "train_pairs.tsv")

    if not train_queries:
        raise RuntimeError("No train queries found. Run data preparation first.")

    valid_qids = [qid for qid in train_queries.keys() if qid in train_pairs]
    if not valid_qids:
        raise RuntimeError("No overlap between train queries and train pairs.")

    required_passage_ids = {pid for qid in valid_qids for pid in train_pairs[qid]}
    max_passages_for_training = int(training_cfg.get("max_passages_for_training", 30000))
    passage_lookup = _load_training_passages(
        path=processed / "passages.jsonl",
        required_ids=required_passage_ids,
        max_passages=max_passages_for_training,
        seed=seed,
    )

    missing_required = required_passage_ids - set(passage_lookup.keys())
    if missing_required:
        raise RuntimeError(f"Missing {len(missing_required)} required training passages")

    runs = training_cfg.get("runs", [])
    if not runs:
        raise RuntimeError("training.runs is empty")

    batch_size = int(training_cfg["batch_size"])
    num_steps = int(training_cfg["num_steps"])
    lr = float(training_cfg["learning_rate"])
    wd = float(training_cfg["weight_decay"])
    grad_clip = float(training_cfg.get("grad_clip_norm", 1.0))
    log_every = int(training_cfg.get("log_every", 50))
    refresh_every = int(training_cfg.get("refresh_every_steps", 200))
    pool_size = int(training_cfg.get("negative_pool_size", 200))
    margin = float(training_cfg.get("curriculum", {}).get("margin", 0.05))
    temperature = float(training_cfg.get("temperature", 0.05))

    summaries: Dict[str, Dict] = {}

    for run_cfg in runs:
        run_name = str(run_cfg["name"])
        mode = str(run_cfg.get("mode", "adaptive")).lower()
        if mode not in {"adaptive", "static"}:
            raise ValueError(f"Unsupported run mode: {mode}")

        LOGGER.info("Starting run=%s mode=%s", run_name, mode)
        run_name_seed = int(hashlib.sha1(run_name.encode("utf-8")).hexdigest()[:6], 16)
        run_seed = seed + (run_name_seed % 1000)
        rng = random.Random(run_seed)
        torch.manual_seed(run_seed)

        model = BiEncoder(config["model"]).to(device)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)
        criterion = nn.CrossEntropyLoss()

        negatives = mine_hard_negatives(
            model=model,
            train_queries={qid: train_queries[qid] for qid in valid_qids},
            positive_ids=train_pairs,
            passage_lookup=passage_lookup,
            device=device,
            pool_size=pool_size,
            target_rank=_difficulty_target_rank(training_cfg["curriculum"], step=1, total_steps=num_steps),
            margin=margin,
            rng=rng,
            max_passages=max_passages_for_training,
        )

        losses: List[float] = []
        start_time = time.time()

        for step in range(1, num_steps + 1):
            model.train()
            batch_qids = [rng.choice(valid_qids) for _ in range(batch_size)]

            q_texts = [train_queries[qid] for qid in batch_qids]
            pos_ids = [rng.choice(train_pairs[qid]) for qid in batch_qids]
            neg_ids = [negatives[qid][0] for qid in batch_qids]

            pos_texts = [passage_lookup[pid] for pid in pos_ids]
            neg_texts = [passage_lookup[nid] for nid in neg_ids]

            q_emb = model.encode_texts(q_texts, device=device)
            pos_emb = model.encode_texts(pos_texts, device=device)
            neg_emb = model.encode_texts(neg_texts, device=device)

            docs = torch.cat([pos_emb, neg_emb], dim=0)
            logits = torch.matmul(q_emb, docs.T) / temperature
            labels = torch.arange(batch_size, device=device)
            loss = criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            losses.append(float(loss.item()))

            if mode == "adaptive" and step % refresh_every == 0 and step < num_steps:
                target_rank = _difficulty_target_rank(
                    training_cfg["curriculum"],
                    step=step,
                    total_steps=num_steps,
                )
                negatives = mine_hard_negatives(
                    model=model,
                    train_queries={qid: train_queries[qid] for qid in valid_qids},
                    positive_ids=train_pairs,
                    passage_lookup=passage_lookup,
                    device=device,
                    pool_size=pool_size,
                    target_rank=target_rank,
                    margin=margin,
                    rng=rng,
                    max_passages=max_passages_for_training,
                )

            if step % log_every == 0 or step == 1 or step == num_steps:
                LOGGER.info(
                    "run=%s step=%d/%d loss=%.5f",
                    run_name,
                    step,
                    num_steps,
                    loss.item(),
                )

        elapsed = time.time() - start_time

        checkpoint_path = ckpt_dir / f"{run_name}.pt"
        torch.save(
            {
                "run_name": run_name,
                "mode": mode,
                "model_state_dict": model.state_dict(),
                "model_config": config["model"],
                "training_config": training_cfg,
            },
            checkpoint_path,
        )

        summary = {
            "run_name": run_name,
            "mode": mode,
            "seed": run_seed,
            "num_steps": num_steps,
            "batch_size": batch_size,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            "elapsed_sec": elapsed,
            "checkpoint_path": str(checkpoint_path),
        }
        summaries[run_name] = summary
        write_json(train_dir / f"{run_name}.json", summary)

    write_json(train_dir / "summary.json", {"runs": summaries, "seed": seed, "device": str(device)})
    LOGGER.info("Training complete. Wrote %d run summaries.", len(summaries))
