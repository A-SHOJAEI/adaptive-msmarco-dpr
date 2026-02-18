# Adaptive Hard-Negative DPR for MS MARCO Passage Retrieval

A PyTorch framework for studying whether **adaptive hard-negative refresh** improves dense passage retrieval compared to static negatives and a BM25 baseline, evaluated on the MS MARCO Passage Ranking benchmark.

## Research Question

Under a fixed training budget, does periodically re-mining hard negatives with a difficulty curriculum improve first-stage dense retrieval quality (MRR@10, Recall@100) versus (1) a strong BM25 sparse baseline and (2) a static-negative ablation?

## Method

- **Encoder**: Dual-encoder (`BiEncoder`) with either a lightweight hash encoder (for smoke tests) or a HuggingFace transformer backbone (`sentence-transformers/all-MiniLM-L6-v2`).
- **Training objective**: In-batch softmax contrastive loss over positive + mined hard-negative passages.
- **Hard-negative mining**: FAISS inner-product ANN search over passage embeddings, with margin filtering to avoid false negatives.
- **Adaptive curriculum**: Target negative rank interpolates from `start_rank` to `end_rank` over training; negatives are refreshed every `refresh_every_steps`.
- **Static ablation**: Mines negatives once at step 1 and reuses them throughout training.

## Comparisons

| System | Description |
|---|---|
| `bm25_baseline` | BM25 sparse retrieval via `rank_bm25` |
| `static_negatives_only` | Dense retriever trained with fixed negatives (mined once) |
| `adaptive_hard_negatives` | Dense retriever with periodic negative refresh + difficulty curriculum |

## Evaluation

- **Metrics**: MRR@10, nDCG@10, Recall@50, Recall@100
- **Significance**: Paired bootstrap test on per-query MRR@10
- **Efficiency**: Queries per second and p95 latency

## Setup and Usage

### Quick smoke test (synthetic data, CPU, ~1 minute)

```bash
make all CONFIG=configs/smoke.yaml
```

This runs the full pipeline on a small synthetic dataset to verify that all components work end-to-end. Results from synthetic data are not meaningful for drawing research conclusions.

### Full MS MARCO experiment (requires GPU)

```bash
# 1. Set up environment
make setup

# 2. Download and prepare MS MARCO data (~3 GB download)
make data CONFIG=configs/full.yaml

# 3. Train adaptive and static models
make train CONFIG=configs/full.yaml

# 4. Evaluate all systems
make eval CONFIG=configs/full.yaml

# 5. Generate report
make report CONFIG=configs/full.yaml
```

Or run everything in one command:

```bash
make all CONFIG=configs/full.yaml
```

### Stepwise commands (without Make)

```bash
export PYTHONPATH=src
python -m adaptive_msmarco_dpr.cli data --config configs/full.yaml
python -m adaptive_msmarco_dpr.cli train --config configs/full.yaml
python -m adaptive_msmarco_dpr.cli eval --config configs/full.yaml
python -m adaptive_msmarco_dpr.cli report --config configs/full.yaml
```

## Project Structure

```
configs/
  smoke.yaml          # Synthetic data smoke test config
  full.yaml           # Full MS MARCO experiment config
src/adaptive_msmarco_dpr/
  cli.py              # Command-line entry point
  config.py           # YAML config loading with defaults
  data/
    prepare.py        # MS MARCO download + synthetic data generation
  models/
    encoder.py        # BiEncoder (hash + HuggingFace backends)
  training/
    trainer.py        # Training loop with adaptive/static negative modes
    miner.py          # FAISS-based hard negative mining
  evaluation/
    evaluator.py      # Dense and BM25 retrieval evaluation
    metrics.py        # MRR, nDCG, Recall computation
    bm25.py           # BM25 retriever wrapper
    bootstrap.py      # Paired bootstrap significance test
    report.py         # Markdown report generation
    report_cmd.py     # Report CLI command
  utils/
    io.py             # File I/O helpers (jsonl, tsv, json)
    repro.py          # Seed setting and device selection
    logging_utils.py  # Logging configuration
```

## Configuration

Training runs are defined in the `training.runs` list in the YAML config. Each run specifies a `name` and a `mode` (`adaptive` or `static`). The adaptive mode refreshes hard negatives every `refresh_every_steps` with a curriculum that moves the target negative rank from `start_rank` toward `end_rank`. The static mode mines negatives once and reuses them.

Key parameters in `configs/full.yaml`:
- `data.source`: `msmarco` for real data, `synthetic` for smoke tests
- `model.encoder_type`: `hf` for transformer, `hash` for lightweight
- `training.num_steps`: Total training steps per run
- `training.refresh_every_steps`: How often to re-mine negatives (adaptive mode)
- `evaluation.bootstrap_resamples`: Number of bootstrap resamples for significance

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA GPU recommended for full experiments
- ~3 GB disk for MS MARCO download, ~10 GB for processed data

## Status

This is a research framework. No pre-computed results are included in the repository. Run the pipeline to generate results on real MS MARCO data.

## License

This project is for research and educational purposes. MS MARCO data is subject to [Microsoft's MS MARCO Terms](https://microsoft.github.io/msmarco/).
