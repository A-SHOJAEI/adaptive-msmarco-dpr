from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict


def render_report(results: Dict, output_path: str | Path) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    systems = results["systems"]

    lines = [
        "# Adaptive Hard-Negative Curriculum Report",
        "",
        f"Generated: {ts}",
        "",
        "## Study Design",
        f"- Baseline: {results['study']['baseline']}",
        f"- Ablation: {results['study']['ablation']}",
        "",
        "## Metrics",
        "| System | MRR@10 | nDCG@10 | Recall@50 | Recall@100 | QPS | p95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for name, payload in systems.items():
        metrics = payload["metrics"]
        efficiency = payload["efficiency"]
        lines.append(
            "| {name} | {mrr:.4f} | {ndcg:.4f} | {r50:.4f} | {r100:.4f} | {qps:.2f} | {p95:.2f} |".format(
                name=name,
                mrr=metrics["mrr@10"],
                ndcg=metrics["ndcg@10"],
                r50=metrics["recall@50"],
                r100=metrics["recall@100"],
                qps=efficiency["queries_per_sec"],
                p95=efficiency["p95_latency_ms"],
            )
        )

    lines.extend(
        [
            "",
            f"## Significance (Paired Bootstrap, {results['config']['bootstrap_resamples']} Resamples)",
            "",
        ]
    )

    for label, sig in results.get("significance", {}).items():
        lines.append(
            f"- {label}: delta={sig['delta']:.6f}, p={sig['p_value']:.6f}, 95% CI=[{sig['ci_low']:.6f}, {sig['ci_high']:.6f}]"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
