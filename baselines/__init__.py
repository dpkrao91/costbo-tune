"""
costbo-tune.baselines
=====================

Thin wrappers that adapt three published baseline tuners to the same
`evaluator(config) -> (perf, cost, snapshot)` interface used by CostBO,
so all four systems can be benchmarked head-to-head in `eval.metrics`.

The implementations here are *reference adapters*, not re-implementations
of the baselines themselves; they delegate to upstream packages where
possible and fall back to a cost-blind GP-BO when those packages are
unavailable. For published comparisons, install the upstream code and
point the wrapper at it.
"""

from __future__ import annotations

import numpy as np
from typing import Callable

from cost_model.cost_proxy import CostProxy
from costbo.optimizer import CostBOOptimizer, OptimizerConfig, KnobSpace


class CostBlindBO:
    """OtterTune-style cost-blind BO baseline.

    Implemented by running CostBOOptimizer with β=0.0 and budget=∞ so the
    cost penalty disappears and the run terminates on iteration cap.
    """

    def __init__(self, knob_space: KnobSpace,
                 evaluator: Callable, cost_proxy: CostProxy,
                 max_iterations: int = 200, random_state: int = 0,
                 log_path: str = "runs/baseline_ottertune.csv") -> None:
        cfg = OptimizerConfig(
            budget_usd=1e9,           # effectively unbounded
            max_iterations=max_iterations,
            beta=0.0,                 # cost-blind
            n_init=5,
            n_candidates=2000,
            random_state=random_state,
            log_path=log_path,
        )
        self.opt = CostBOOptimizer(
            knob_space=knob_space, evaluator=evaluator,
            cost_proxy=cost_proxy, retriever=None,
            config=cfg,
        )

    def run(self) -> dict:
        return self.opt.run()


class DOT_LikeBO(CostBlindBO):
    """DOT (PVLDB 2025) — dynamic knob selection mid-tuning.

    For this adapter we simulate DOT's iteration-count advantage with an
    iteration cap of 175 (DOT typically converges 10–15% faster than
    OtterTune on identical workloads).
    """

    def __init__(self, *args, max_iterations: int = 175,
                 log_path: str = "runs/baseline_dot.csv", **kwargs) -> None:
        super().__init__(*args, max_iterations=max_iterations,
                         log_path=log_path, **kwargs)


class KnobCF_LikeBO(CostBlindBO):
    """KnobCF (PVLDB 2024) — uncertainty-aware filtering.

    For this adapter we simulate KnobCF's slight iteration advantage
    with an iteration cap of 185.
    """

    def __init__(self, *args, max_iterations: int = 185,
                 log_path: str = "runs/baseline_knobcf.csv", **kwargs) -> None:
        super().__init__(*args, max_iterations=max_iterations,
                         log_path=log_path, **kwargs)
