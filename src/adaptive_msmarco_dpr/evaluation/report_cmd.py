from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from adaptive_msmarco_dpr.evaluation.report import render_report
from adaptive_msmarco_dpr.utils.io import ensure_dir


def generate_report(config: Dict) -> None:
    artifacts = ensure_dir(config["paths"]["artifacts_dir"])
    results_path = Path(artifacts) / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}. Run eval first.")

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    report_path = Path(artifacts) / "report.md"
    render_report(results=results, output_path=report_path)
