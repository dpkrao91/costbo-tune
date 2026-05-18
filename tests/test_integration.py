"""End-to-end optimiser smoke test (no DBMS, synthetic evaluator)."""

import json
import os
import tempfile

import pandas as pd

from cost_model.cost_proxy import CostProxy, FEATURE_COLUMNS
from cost_model.profiler import generate_synthetic_profile_dataset
from costbo.optimizer import (
    CostBOOptimizer, OptimizerConfig, KnobSpace, KnobSpec,
)
from benchmarks.runner import make_synthetic_evaluator


def _toy_knob_space():
    return KnobSpace([
        KnobSpec("knob_a", low=10, high=1000, log_scale=True),
        KnobSpec("knob_b", low=0, high=100, log_scale=False),
        KnobSpec("knob_c", low=1, high=64, log_scale=False),
        KnobSpec("knob_d", low=1024, high=1_048_576, log_scale=True),
        KnobSpec("knob_e", low=0, high=1, log_scale=False),
        KnobSpec("knob_f", low=10, high=10_000, log_scale=True),
    ])


def test_end_to_end_synthetic_run(tmp_path):
    df = generate_synthetic_profile_dataset(n_rows=500, seed=1)
    proxy = CostProxy().fit(df[list(FEATURE_COLUMNS)], df["cost_usd"].values)

    knob_space = _toy_knob_space()
    evaluator = make_synthetic_evaluator(knob_space, workload="tpcc", seed=0)

    log = tmp_path / "run.csv"
    cfg = OptimizerConfig(
        budget_usd=0.10, max_iterations=20, beta=0.5,
        n_init=4, n_candidates=300, verbose=False,
        log_path=str(log),
    )
    opt = CostBOOptimizer(knob_space, evaluator, proxy, config=cfg)
    result = opt.run()

    assert result["status"] == "ok"
    assert result["total_iterations"] >= cfg.n_init
    assert result["total_cost_usd"] <= cfg.budget_usd * 1.1  # allow tiny slop
    assert log.exists()
    # CSV log is well-formed.
    rows = pd.read_csv(log)
    assert {"iteration", "performance", "cost_usd",
            "cumulative_cost", "knob_config_json"} <= set(rows.columns)
    assert len(rows) == result["total_iterations"]


def test_beta_zero_matches_standard_bo_choice():
    """At β=0 the cost penalty should not affect candidate ranking — the
    chosen iteration count is bounded only by the iteration cap, not by
    cost."""
    df = generate_synthetic_profile_dataset(n_rows=300, seed=2)
    proxy = CostProxy().fit(df[list(FEATURE_COLUMNS)], df["cost_usd"].values)
    knob_space = _toy_knob_space()
    evaluator = make_synthetic_evaluator(knob_space, seed=0)

    cfg = OptimizerConfig(budget_usd=1.0, max_iterations=15, beta=0.0,
                          n_init=4, n_candidates=300, verbose=False,
                          log_path=str("/tmp/_beta0.csv"))
    if os.path.exists(cfg.log_path):
        os.remove(cfg.log_path)
    opt = CostBOOptimizer(knob_space, evaluator, proxy, config=cfg)
    res = opt.run()
    assert res["total_iterations"] == cfg.max_iterations
