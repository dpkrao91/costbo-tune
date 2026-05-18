"""
costbo-tune.cost_model.cost_proxy
=================================

RandomForest-based cost proxy that predicts per-iteration tuning cost (USD)
from a 12-dim workload + knob-delta + environment feature vector.

Trained on profiling data collected by `cost_model.profiler`. The trained
model is consumed by the cost-penalised acquisition function inside the
BO loop (`costbo.acquisition.CostPenalisedEI`).
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error


# Canonical feature order — keep stable so the model can be reloaded across
# CostBO-Tune versions without re-training.
FEATURE_COLUMNS: tuple[str, ...] = (
    # Workload features (6)
    "query_count",
    "avg_rows_examined",
    "select_ratio",
    "write_ratio",
    "join_depth",
    "index_usage_ratio",
    # Knob-delta features (4)
    "memory_knob_delta",
    "io_knob_delta",
    "concurrency_knob_delta",
    "buffer_pool_size_mb",
    # Environment features (2)
    "instance_vcpu_count",
    "instance_memory_gb",
)


@dataclass
class CostProxyMetrics:
    """Holds 5-fold CV evaluation metrics for the cost proxy."""
    mean_r2: float
    std_r2: float
    mean_mae_usd: float
    feature_importances: dict[str, float]


class CostProxy:
    """Predicts iteration cost (USD) from a 12-dim feature vector.

    The model is a RandomForestRegressor — chosen over a deep model for two
    reasons: (1) cost is a low-noise, low-dimensional regression problem
    where ensembles dominate, and (2) inference is gradient-free and very
    cheap, important when the BO inner loop evaluates the cost proxy
    thousands of times per acquisition optimisation step.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 8,
                 min_samples_leaf: int = 5, random_state: int = 42) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CostProxy":
        """Fit the model on profiling data.

        Parameters
        ----------
        X : DataFrame with columns FEATURE_COLUMNS
        y : 1-D array of iteration costs in USD
        """
        X = self._validate_features(X)
        self.model.fit(X.values, np.asarray(y, dtype=float))
        self.is_fitted = True
        return self

    def cross_validate(self, X: pd.DataFrame, y: np.ndarray,
                       n_splits: int = 5) -> CostProxyMetrics:
        """5-fold CV for model validation. Re-fits on full data afterwards."""
        X = self._validate_features(X)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
        r2_scores, mae_scores = [], []
        for train_idx, val_idx in kf.split(X):
            mdl = RandomForestRegressor(
                n_estimators=self.model.n_estimators,
                max_depth=self.model.max_depth,
                min_samples_leaf=self.model.min_samples_leaf,
                random_state=self.model.random_state, n_jobs=-1,
            )
            mdl.fit(X.values[train_idx], y[train_idx])
            preds = mdl.predict(X.values[val_idx])
            r2_scores.append(r2_score(y[val_idx], preds))
            mae_scores.append(mean_absolute_error(y[val_idx], preds))

        # Re-fit on full data for downstream prediction.
        self.fit(X, y)

        return CostProxyMetrics(
            mean_r2=float(np.mean(r2_scores)),
            std_r2=float(np.std(r2_scores)),
            mean_mae_usd=float(np.mean(mae_scores)),
            feature_importances=dict(zip(
                FEATURE_COLUMNS, self.model.feature_importances_.tolist()
            )),
        )

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict cost(s) in USD. Accepts a DataFrame or raw 2-D ndarray."""
        if not self.is_fitted:
            raise RuntimeError("CostProxy.predict called before fit().")
        if isinstance(X, pd.DataFrame):
            X = self._validate_features(X).values
        elif isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if X.shape[1] != len(FEATURE_COLUMNS):
                raise ValueError(
                    f"Expected {len(FEATURE_COLUMNS)} features, got {X.shape[1]}"
                )
        preds = self.model.predict(X)
        # Cost is non-negative by definition; clip tiny negative noise.
        return np.clip(preds, a_min=0.0, a_max=None)

    def predict_with_uncertainty(self, X: pd.DataFrame | np.ndarray
                                 ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and per-tree std of cost predictions.

        Used to construct an Upper Confidence Bound on cost when the BO
        loop is running in cost-safe mode (i.e., we want to *over*-budget
        rather than risk a runaway).
        """
        if not self.is_fitted:
            raise RuntimeError("predict_with_uncertainty called before fit().")
        if isinstance(X, pd.DataFrame):
            X = self._validate_features(X).values
        elif isinstance(X, np.ndarray) and X.ndim == 1:
            X = X.reshape(1, -1)

        per_tree = np.stack([t.predict(X) for t in self.model.estimators_])
        mean = per_tree.mean(axis=0)
        std = per_tree.std(axis=0)
        return np.clip(mean, 0.0, None), std

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path: str) -> "CostProxy":
        with open(path, "rb") as f:
            model = pickle.load(f)
        instance = cls()
        instance.model = model
        instance.is_fitted = True
        return instance

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_features(X: pd.DataFrame) -> pd.DataFrame:
        missing = set(FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"CostProxy: missing feature columns {missing}")
        return X[list(FEATURE_COLUMNS)]


def build_features(workload_snapshot: dict, knob_delta: dict,
                   env: dict) -> pd.DataFrame:
    """Convenience helper: assemble a single-row DataFrame with the canonical
    feature order from the raw dicts produced by the workload collector and
    knob applicator.
    """
    row = {
        "query_count":            float(workload_snapshot.get("query_count", 0.0)),
        "avg_rows_examined":      float(workload_snapshot.get("avg_rows_examined", 0.0)),
        "select_ratio":           float(workload_snapshot.get("select_ratio", 0.0)),
        "write_ratio":            float(workload_snapshot.get("write_ratio", 0.0)),
        "join_depth":             float(workload_snapshot.get("join_depth", 0.0)),
        "index_usage_ratio":      float(workload_snapshot.get("index_usage_ratio", 0.0)),
        "memory_knob_delta":      float(knob_delta.get("memory_delta", 0.0)),
        "io_knob_delta":          float(knob_delta.get("io_delta", 0.0)),
        "concurrency_knob_delta": float(knob_delta.get("concurrency_delta", 0.0)),
        "buffer_pool_size_mb":    float(knob_delta.get("buffer_pool_size_mb", 0.0)),
        "instance_vcpu_count":    float(env.get("vcpu_count", 2)),
        "instance_memory_gb":     float(env.get("memory_gb", 4)),
    }
    return pd.DataFrame([row], columns=list(FEATURE_COLUMNS))
