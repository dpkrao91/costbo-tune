"""
costbo-tune.costbo.optimizer
============================

Main CostBO-Tune optimisation loop. Combines:
    - GP surrogate over (knob -> performance)
    - Cost-Penalised EI acquisition
    - CostProxy for per-iteration cost prediction
    - Warm-start retriever for seed configurations
    - Hard cumulative-budget termination

The loop is intentionally simple and synchronous; for parallel BO with
multi-instance evaluation, swap `_propose_candidate` for the BoTorch
batched acquisition optimiser.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from cost_model.cost_proxy import CostProxy, FEATURE_COLUMNS
from warm_start.fingerprint import FINGERPRINT_DIM, build_fingerprint
from warm_start.retriever import WarmStartRetriever
from costbo.acquisition import cost_penalised_ei
from costbo.surrogate import SklearnGP


# ====================================================================== #
# Knob-space utilities
# ====================================================================== #
@dataclass
class KnobSpec:
    """One tunable knob."""
    name: str
    low: float
    high: float
    log_scale: bool = False

    def sample(self, rng: np.random.Generator) -> float:
        if self.log_scale:
            return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def normalise(self, value: float) -> float:
        if self.log_scale:
            return (np.log(value) - np.log(self.low)) / (
                np.log(self.high) - np.log(self.low) + 1e-12)
        return (value - self.low) / (self.high - self.low + 1e-12)

    def denormalise(self, u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        if self.log_scale:
            return float(np.exp(
                np.log(self.low) + u * (np.log(self.high) - np.log(self.low))))
        return float(self.low + u * (self.high - self.low))


class KnobSpace:
    """Ordered collection of KnobSpec; converts to/from a unit hypercube."""

    def __init__(self, specs: list[KnobSpec]) -> None:
        self.specs = list(specs)

    @property
    def dim(self) -> int:
        return len(self.specs)

    def lhs(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Latin-Hypercube initial sample in unit hypercube."""
        u = np.zeros((n, self.dim))
        for d in range(self.dim):
            perm = rng.permutation(n)
            u[:, d] = (perm + rng.uniform(0, 1, size=n)) / n
        return u

    def random_unit(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(0, 1, size=(n, self.dim))

    def to_config(self, u: np.ndarray) -> dict[str, float]:
        u = np.asarray(u).reshape(-1)
        return {s.name: s.denormalise(u[i]) for i, s in enumerate(self.specs)}

    def from_config(self, cfg: dict[str, float]) -> np.ndarray:
        return np.asarray([s.normalise(cfg[s.name]) for s in self.specs])


# ====================================================================== #
# Trial bookkeeping
# ====================================================================== #
@dataclass
class Trial:
    iteration: int
    knob_unit: list[float]
    knob_config: dict[str, float]
    performance: float
    cost_usd: float
    cumulative_cost: float
    wall_time_sec: float
    source: str   # "warm_start" | "bo" | "lhs_init"


@dataclass
class OptimizerConfig:
    budget_usd: float = 5.00
    max_iterations: int = 200
    beta: float = 0.5
    warm_start_k: int = 5
    n_init: int = 5
    n_candidates: int = 2000
    minimise: bool = False
    random_state: int = 0
    log_path: str = "runs/run.csv"
    verbose: bool = True


# ====================================================================== #
# Main optimiser
# ====================================================================== #
class CostBOOptimizer:
    """The main loop: see Algorithm 1 in the paper."""

    def __init__(self,
                 knob_space: KnobSpace,
                 evaluator: Callable[[dict], tuple[float, float, dict]],
                 cost_proxy: CostProxy,
                 retriever: Optional[WarmStartRetriever] = None,
                 env_features: Optional[dict] = None,
                 config: Optional[OptimizerConfig] = None) -> None:
        """
        Parameters
        ----------
        knob_space  : KnobSpace defining the search domain
        evaluator   : callable(config) -> (performance, cost_usd, snapshot)
                      `performance` is throughput by default (higher better)
                      `snapshot` carries workload features used by cost proxy
        cost_proxy  : trained CostProxy instance
        retriever   : optional WarmStartRetriever for fingerprint warm-start
        env_features: dict with vcpu_count / memory_gb for the cost proxy
        config      : OptimizerConfig
        """
        self.knob_space = knob_space
        self.evaluator = evaluator
        self.cost_proxy = cost_proxy
        self.retriever = retriever
        self.env_features = env_features or {"vcpu_count": 2, "memory_gb": 4}
        self.cfg = config or OptimizerConfig()

        self.rng = np.random.default_rng(self.cfg.random_state)
        self.gp = SklearnGP(random_state=self.cfg.random_state)
        self.trials: list[Trial] = []
        self._session_workload_features = self._default_workload_features()

        os.makedirs(os.path.dirname(self.cfg.log_path) or ".", exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def run(self, workload_query_log: Optional[list[dict]] = None,
            sys_metrics: Optional[dict] = None) -> dict:
        """Run the full optimisation loop and return the best trial info."""
        wall_t0 = time.time()

        # ---------- Warm start ----------
        init_configs, init_source = self._build_initial_set(
            workload_query_log, sys_metrics
        )
        for cfg in init_configs:
            self._evaluate_and_log(cfg, source=init_source)
            if self._budget_exhausted():
                return self._finalise(wall_t0)

        # ---------- BO loop ----------
        while (len(self.trials) < self.cfg.max_iterations
               and not self._budget_exhausted()):
            X = np.asarray([t.knob_unit for t in self.trials])
            y = np.asarray([t.performance for t in self.trials])
            self.gp.fit(X, y)

            x_next_unit, predicted_cost = self._propose_candidate()
            cumul = self._cumulative_cost() + predicted_cost
            if cumul > self.cfg.budget_usd:
                # Re-propose under hard constraint c <= budget - spent
                x_next_unit, predicted_cost = self._propose_candidate(
                    hard_cost_cap=self.cfg.budget_usd - self._cumulative_cost()
                )
                if x_next_unit is None:
                    break
            cfg_dict = self.knob_space.to_config(x_next_unit)
            self._evaluate_and_log(cfg_dict, source="bo",
                                   knob_unit=x_next_unit.tolist())

        return self._finalise(wall_t0)

    # ------------------------------------------------------------------ #
    # Warm-start construction
    # ------------------------------------------------------------------ #
    def _build_initial_set(self, query_log, sys_metrics
                           ) -> tuple[list[dict], str]:
        """Either retrieve historical configs by fingerprint similarity,
        or fall back to a Latin-hypercube sample."""
        if self.retriever and query_log and sys_metrics:
            fp = build_fingerprint(query_log, sys_metrics)
            hits = self.retriever.top_k_by_performance(
                fp, candidate_k=20, top_k=self.cfg.warm_start_k)
            if hits:
                if self.cfg.verbose:
                    print(f"[warm_start] {len(hits)} historical configs "
                          f"retrieved (best perf={hits[0]['perf']:.2f})")
                return [h["config"] for h in hits], "warm_start"

        if self.cfg.verbose:
            print(f"[warm_start] cold start; using LHS init "
                  f"(n={self.cfg.n_init})")
        u = self.knob_space.lhs(self.cfg.n_init, self.rng)
        return [self.knob_space.to_config(u[i]) for i in range(u.shape[0])], \
               "lhs_init"

    # ------------------------------------------------------------------ #
    # Acquisition optimisation (random search over n_candidates)
    # ------------------------------------------------------------------ #
    def _propose_candidate(self, hard_cost_cap: Optional[float] = None
                           ) -> tuple[Optional[np.ndarray], float]:
        cand_u = self.knob_space.random_unit(self.cfg.n_candidates, self.rng)
        mu, sigma = self.gp.predict(cand_u)
        best_f = self._incumbent()

        # Cost proxy: feed a coarse feature row (knob deltas approximated
        # from candidate magnitudes). The exact knob-delta encoding is
        # workload-dependent; here we use a simple normalisation.
        cost_features = self._candidates_to_cost_features(cand_u)
        c_hat = self.cost_proxy.predict(cost_features)

        alpha = cost_penalised_ei(
            mu=mu, sigma=sigma, best_f=best_f, cost_pred=c_hat,
            beta=self.cfg.beta, minimise=self.cfg.minimise,
        )
        if hard_cost_cap is not None:
            # Mask out candidates above the cap.
            mask = c_hat <= hard_cost_cap
            if not mask.any():
                return None, 0.0
            alpha = np.where(mask, alpha, -np.inf)

        idx = int(np.argmax(alpha))
        return cand_u[idx], float(c_hat[idx])

    def _candidates_to_cost_features(self, cand_u: np.ndarray
                                     ) -> "np.ndarray":
        """Build a (n,12) cost-feature matrix for candidates.

        Workload features (cols 0..5) and env features (cols 10..11) are
        held at session-level constants. Knob deltas (cols 6..9) are derived
        from the candidate's unit-cube coordinates: we use the mean
        coordinate in the memory / IO / concurrency knob blocks as a coarse
        proxy. Buffer-pool size is interpreted in MB on a 128..8192 scale.

        This approximation is intentionally rough — the cost proxy is a
        regulariser, not the ground truth. The hard budget is the real
        guarantee.
        """
        n = cand_u.shape[0]
        # Session-level workload features (filled by the optimiser caller
        # in production; here we use neutral defaults).
        wl = self._session_workload_features
        env = self.env_features

        # Crude knob-block means; in production, map knob indices to
        # semantic groups defined in knob_space JSON.
        d = self.knob_space.dim
        third = max(d // 3, 1)
        memory_block = cand_u[:, :third].mean(axis=1) - 0.5
        io_block = cand_u[:, third:2 * third].mean(axis=1) - 0.5
        conc_block = cand_u[:, 2 * third:].mean(axis=1) - 0.5
        bp_mb = 128.0 + cand_u[:, 0] * (8192.0 - 128.0)

        feats = np.column_stack([
            np.full(n, wl["query_count"]),
            np.full(n, wl["avg_rows_examined"]),
            np.full(n, wl["select_ratio"]),
            np.full(n, wl["write_ratio"]),
            np.full(n, wl["join_depth"]),
            np.full(n, wl["index_usage_ratio"]),
            memory_block,
            io_block,
            conc_block,
            bp_mb,
            np.full(n, env["vcpu_count"]),
            np.full(n, env["memory_gb"]),
        ])
        return feats

    # ------------------------------------------------------------------ #
    # Evaluation, logging, bookkeeping
    # ------------------------------------------------------------------ #
    def _evaluate_and_log(self, knob_config: dict, source: str,
                          knob_unit: Optional[list[float]] = None) -> None:
        wall_t0 = time.time()
        perf, cost_usd, snapshot = self.evaluator(knob_config)
        wall_t = time.time() - wall_t0

        if knob_unit is None:
            knob_unit = self.knob_space.from_config(knob_config).tolist()

        # Cache workload features for the cost-feature builder on next iter.
        self._session_workload_features = snapshot.get(
            "workload_features", self._default_workload_features()
        )

        trial = Trial(
            iteration=len(self.trials),
            knob_unit=list(knob_unit),
            knob_config=knob_config,
            performance=float(perf),
            cost_usd=float(cost_usd),
            cumulative_cost=self._cumulative_cost() + float(cost_usd),
            wall_time_sec=float(wall_t),
            source=source,
        )
        self.trials.append(trial)
        self._append_csv_row(trial)

        if self.cfg.verbose:
            print(f"[iter {trial.iteration:03d}] src={source:<10s} "
                  f"perf={perf:8.2f}  cost=${cost_usd:.4f}  "
                  f"cumul=${trial.cumulative_cost:.4f}")

    def _append_csv_row(self, trial: Trial) -> None:
        write_header = not os.path.exists(self.cfg.log_path)
        with open(self.cfg.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["iteration", "source", "performance",
                            "cost_usd", "cumulative_cost", "wall_time_sec",
                            "knob_config_json"])
            w.writerow([trial.iteration, trial.source, trial.performance,
                        trial.cost_usd, trial.cumulative_cost,
                        trial.wall_time_sec, json.dumps(trial.knob_config)])

    def _incumbent(self) -> float:
        if not self.trials:
            return -np.inf
        ys = [t.performance for t in self.trials]
        return float(min(ys) if self.cfg.minimise else max(ys))

    def _cumulative_cost(self) -> float:
        return sum(t.cost_usd for t in self.trials)

    def _budget_exhausted(self) -> bool:
        return self._cumulative_cost() >= self.cfg.budget_usd

    def _default_workload_features(self) -> dict:
        return dict(query_count=1000.0, avg_rows_examined=100.0,
                    select_ratio=0.7, write_ratio=0.3,
                    join_depth=1.0, index_usage_ratio=0.9)

    def _finalise(self, wall_t0: float) -> dict:
        if not self.trials:
            return {"status": "no_trials"}
        best = (min(self.trials, key=lambda t: t.performance)
                if self.cfg.minimise
                else max(self.trials, key=lambda t: t.performance))
        return {
            "status": "ok",
            "best_config": best.knob_config,
            "best_performance": best.performance,
            "best_iteration": best.iteration,
            "total_cost_usd": self._cumulative_cost(),
            "total_iterations": len(self.trials),
            "wall_time_sec": time.time() - wall_t0,
            "budget_usd": self.cfg.budget_usd,
            "beta": self.cfg.beta,
        }

    # ------------------------------------------------------------------ #
    # Defaults if the evaluator omits workload snapshot
    # ------------------------------------------------------------------ #
    _session_workload_features: dict = None  # type: ignore
