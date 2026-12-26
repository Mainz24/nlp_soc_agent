"""Latency statistics helpers for inference benchmarking."""

from __future__ import annotations

import numpy as np


def latency_percentiles(latencies: list[float]) -> dict[str, float | int]:
    """Return p50, p95, mean and count for a list of latencies in seconds.

    Empty input returns zeros for all fields.
    """
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "count": 0}

    arr = np.asarray(latencies, dtype=float)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean = float(np.mean(arr))

    return {
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "mean": round(mean, 4),
        "count": int(len(arr)),
    }
