from __future__ import annotations

import argparse

from adaptive_msmarco_dpr.config import load_config
from adaptive_msmarco_dpr.data.prepare import prepare_data
from adaptive_msmarco_dpr.evaluation.evaluator import evaluate
from adaptive_msmarco_dpr.evaluation.report_cmd import generate_report
from adaptive_msmarco_dpr.training.trainer import train
from adaptive_msmarco_dpr.utils.logging_utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive MS MARCO DPR research pipeline")
    parser.add_argument("command", choices=["data", "train", "eval", "report"])
    parser.add_argument("--config", default="configs/smoke.yaml", help="Path to YAML config")
    return parser


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)

    if args.command == "data":
        prepare_data(config)
        return
    if args.command == "train":
        train(config)
        return
    if args.command == "eval":
        evaluate(config)
        return
    if args.command == "report":
        generate_report(config)
        return

    raise ValueError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
