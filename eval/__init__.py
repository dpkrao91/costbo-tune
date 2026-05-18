"""Evaluation utilities: metrics + plotting."""
from .metrics import (
    best_so_far, iters_to_threshold, pdr_percent, crr_percent, compare,
    ComparisonResult,
)

__all__ = [
    "best_so_far", "iters_to_threshold",
    "pdr_percent", "crr_percent", "compare", "ComparisonResult",
]
