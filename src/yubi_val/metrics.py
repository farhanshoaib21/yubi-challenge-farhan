"""Uncertainty-quality metrics: coverage (+Wilson CI), width, Winkler interval score, conditional coverage."""
from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def coverage(y, lo, hi) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi, cap: float = 1e4) -> float:
    return float(np.mean(np.minimum(hi - lo, cap)))


def interval_score(y, lo, hi, alpha, cap: float = 1e4) -> float:
    """Gneiting-Raftery interval score (lower is better); infinite bounds are capped at +/-cap."""
    lo, hi = np.maximum(lo, -cap), np.minimum(hi, cap)
    return float(np.mean((hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)))


def bucket_coverage(y, lo, hi, bucket_var, n_buckets: int = 3) -> list[float]:
    edges = np.quantile(bucket_var, np.linspace(0, 1, n_buckets + 1)[1:-1])
    b = np.searchsorted(edges, bucket_var)
    return [coverage(y[b == k], lo[b == k], hi[b == k]) for k in range(n_buckets)]
