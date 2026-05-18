"""
costbo-tune.eval.metrics
========================

Standard evaluation metrics for tuner comparison:

    PDR = performance degradation ratio (%)
    CRR = cost reduction ratio (%)
    CQE = cost-quality efficiency = CRR / max(PDR, 0.1)
    T95 = iterations to reach 95% of baseline peak

All metrics expect two run series: baseline (e.g., OtterTune) and treatment
(e.g., CostBO). Each series is a list of `Trial`-like dicts with at least
`performance`, `cost_usd`, and `cumulative_cost`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class ComparisonResult:
    baseline_name: str
    treatment_name: str
    pdr_percent: float
    crr_percent: float
    cqe: float
    t95_baseline: int
    t95_treatment: int
    p_value_wilcoxon: float
    baseline_peak: float
    treatment_peak: float
    baseline_total_cost: float
    treatment_total_cost: float


def best_so_far(perfs: Sequence[float], minimise: bool = False
                ) -> np.ndarray:
    """Cumulative best performance across iterations."""
    a = np.asarray(perfs, dtype=float)
    return np.minimum.accumulate(a) if minimise else np.maximum.accumulate(a)


def iters_to_threshold(perfs: Sequence[float], threshold: float,
                       minimise: bool = False) -> int:
    """First iteration index where best-so-far crosses threshold.
    Returns len(perfs) if never reached."""
    bsf = best_so_far(perfs, minimise=minimise)
    if minimise:
        hit = np.where(bsf <= threshold)[0]
    else:
        hit = np.where(bsf >= threshold)[0]
    return int(hit[0]) if hit.size else len(perfs)


def pdr_percent(baseline_peak: float, treatment_peak: float,
                minimise: bool = False) -> float:
    if minimise:
        # Lower-is-better: degradation = (treatment - baseline) / baseline
        return 100.0 * (treatment_peak - baseline_peak) / max(
            abs(baseline_peak), 1e-12
        )
    return 100.0 * (baseline_peak - treatment_peak) / max(
        abs(baseline_peak), 1e-12
    )


def crr_percent(baseline_cost: float, treatment_cost: float) -> float:
    return 100.0 * (baseline_cost - treatment_cost) / max(baseline_cost, 1e-12)


def compare(baseline_perfs: Sequence[float], baseline_costs: Sequence[float],
            treatment_perfs: Sequence[float], treatment_costs: Sequence[float],
            baseline_name: str = "Baseline",
            treatment_name: str = "Treatment",
            minimise: bool = False) -> ComparisonResult:
    """Full comparison + Wilcoxon signed-rank test."""
    b_bsf = best_so_far(baseline_perfs, minimise=minimise)
    t_bsf = best_so_far(treatment_perfs, minimise=minimise)
    b_peak = float(b_bsf[-1])
    t_peak = float(t_bsf[-1])
    b_total = float(np.sum(baseline_costs))
    t_total = float(np.sum(treatment_costs))

    pdr = pdr_percent(b_peak, t_peak, minimise=minimise)
    crr = crr_percent(b_total, t_total)
    cqe = crr / max(pdr, 0.1)

    threshold = 0.95 * b_peak if not minimise else 1.05 * b_peak
    t95_b = iters_to_threshold(baseline_perfs, threshold, minimise=minimise)
    t95_t = iters_to_threshold(treatment_perfs, threshold, minimise=minimise)

    # Pair on common length for Wilcoxon.
    n = min(len(baseline_perfs), len(treatment_perfs))
    if n >= 5:
        try:
            _, p = wilcoxon(baseline_perfs[:n], treatment_perfs[:n])
        except ValueError:
            p = float("nan")
    else:
        p = float("nan")

    return ComparisonResult(
        baseline_name=baseline_name, treatment_name=treatment_name,
        pdr_percent=pdr, crr_percent=crr, cqe=cqe,
        t95_baseline=t95_b, t95_treatment=t95_t,
        p_value_wilcoxon=float(p),
        baseline_peak=b_peak, treatment_peak=t_peak,
        baseline_total_cost=b_total, treatment_total_cost=t_total,
    )
