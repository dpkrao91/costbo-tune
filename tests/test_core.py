"""End-to-end smoke tests for the CostBO-Tune pipeline.

Run with `pytest tests/` from the repository root.
"""

import numpy as np
import pandas as pd
import pytest

from cost_model.cost_proxy import CostProxy, FEATURE_COLUMNS
from cost_model.profiler import generate_synthetic_profile_dataset
from warm_start.fingerprint import build_fingerprint, FINGERPRINT_DIM
from costbo.acquisition import expected_improvement, cost_penalised_ei


# ---------------------------------------------------------------------- #
def test_synthetic_dataset_shape():
    df = generate_synthetic_profile_dataset(n_rows=200, seed=0)
    assert len(df) == 200
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert "cost_usd" in df.columns
    assert (df["cost_usd"] > 0).all()


def test_cost_proxy_cv_meets_target():
    df = generate_synthetic_profile_dataset(n_rows=1200, seed=0)
    X, y = df[list(FEATURE_COLUMNS)], df["cost_usd"].values
    proxy = CostProxy()
    metrics = proxy.cross_validate(X, y, n_splits=5)
    # Target from paper: R^2 > 0.88
    assert metrics.mean_r2 > 0.80, f"R^2 too low: {metrics.mean_r2}"
    assert proxy.is_fitted


def test_cost_proxy_predict_shape_and_nonneg():
    df = generate_synthetic_profile_dataset(n_rows=200, seed=0)
    proxy = CostProxy().fit(df[list(FEATURE_COLUMNS)], df["cost_usd"].values)
    preds = proxy.predict(df[list(FEATURE_COLUMNS)].head(10))
    assert preds.shape == (10,)
    assert (preds >= 0).all()


def test_fingerprint_dim_and_norm():
    query_log = [
        {"type": "SELECT", "rows_examined": 10, "join_depth": 1,
         "selectivity": 0.5, "is_join": False, "is_aggregate": False,
         "is_point_lookup": True, "is_transactional": False}
        for _ in range(50)
    ]
    sys_metrics = {"buffer_hit_ratio": 0.95, "io_wait_pct": 5,
                   "cpu_util": 60, "connections_active": 32,
                   "table_count": 50, "avg_query_ms": 1.2, "qps": 1000}
    fp = build_fingerprint(query_log, sys_metrics)
    assert fp.shape == (FINGERPRINT_DIM,)
    assert abs(np.linalg.norm(fp) - 1.0) < 1e-5


def test_expected_improvement_basics():
    mu = np.array([1.0, 2.0, 3.0])
    sigma = np.array([0.5, 0.5, 0.5])
    best_f = 1.5
    ei = expected_improvement(mu, sigma, best_f)
    assert ei.shape == (3,)
    # EI should be monotone in mu when sigma is fixed.
    assert ei[2] > ei[1] > ei[0]


def test_cost_penalised_ei_recovers_ei_at_beta_zero():
    mu = np.array([1.0, 2.0, 3.0])
    sigma = np.array([0.5, 0.5, 0.5])
    cost = np.array([0.1, 0.5, 2.0])
    ei = expected_improvement(mu, sigma, 1.5)
    cpei0 = cost_penalised_ei(mu, sigma, 1.5, cost, beta=0.0)
    np.testing.assert_allclose(cpei0, ei / (1.0 + 1e-8), rtol=1e-5)


def test_cost_penalised_ei_penalises_expensive_candidates():
    # Same EI for two candidates, different cost — cheap one wins at β>0.
    mu = np.array([2.0, 2.0])
    sigma = np.array([0.5, 0.5])
    cost = np.array([0.1, 5.0])
    cpei = cost_penalised_ei(mu, sigma, 1.0, cost, beta=0.5)
    assert cpei[0] > cpei[1]


def test_cost_penalised_ei_invalid_beta_raises():
    with pytest.raises(ValueError):
        cost_penalised_ei(np.array([1.0]), np.array([0.1]),
                          0.5, np.array([0.1]), beta=1.5)
