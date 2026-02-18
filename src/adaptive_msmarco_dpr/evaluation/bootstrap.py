from __future__ import annotations

import random
from typing import Dict, List


def paired_bootstrap_test(
    system_a: Dict[str, float],
    system_b: Dict[str, float],
    resamples: int,
    seed: int,
) -> Dict[str, float]:
    shared_qids = sorted(set(system_a.keys()) & set(system_b.keys()))
    if not shared_qids:
        return {"delta": 0.0, "p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0}

    rng = random.Random(seed)
    deltas: List[float] = []

    for _ in range(resamples):
        sample = [rng.choice(shared_qids) for _ in range(len(shared_qids))]
        a_mean = sum(system_a[qid] for qid in sample) / len(sample)
        b_mean = sum(system_b[qid] for qid in sample) / len(sample)
        deltas.append(a_mean - b_mean)

    deltas_sorted = sorted(deltas)
    mid_delta = sum(deltas) / len(deltas)

    low_idx = int(0.025 * len(deltas_sorted))
    high_idx = int(0.975 * len(deltas_sorted))
    ci_low = deltas_sorted[low_idx]
    ci_high = deltas_sorted[min(high_idx, len(deltas_sorted) - 1)]

    p_non_positive = sum(1 for d in deltas if d <= 0.0) / len(deltas)
    p_non_negative = sum(1 for d in deltas if d >= 0.0) / len(deltas)
    p_value = min(1.0, 2 * min(p_non_positive, p_non_negative))

    return {
        "delta": mid_delta,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }
