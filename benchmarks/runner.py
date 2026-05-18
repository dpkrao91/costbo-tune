"""
costbo-tune.benchmarks.runner
=============================

Pluggable benchmark runners. Each runner exposes a single function

    run(db_conn, knob_config, duration_sec) -> (performance, snapshot)

`performance` is throughput (TPS) for OLTP / inverse-latency for OLAP.
`snapshot` includes the workload features used by the cost proxy.

A `synthetic_evaluator` is provided for environments where the real DBMS
benchmarks (sysbench, tpcc-mysql, dbgen) are not available. It produces a
deterministic-but-non-trivial response surface so the optimiser can be
exercised end-to-end in CI.
"""

from __future__ import annotations

import math
import subprocess
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------- #
# Real-DBMS runners (skeleton; require external binaries to be installed)
# ---------------------------------------------------------------------- #
def run_tpcc(host: str, port: int, user: str, password: str,
             warehouses: int = 10, duration_sec: int = 60) -> dict:
    """Invoke tpcc-mysql against a live MySQL instance.

    Returns {tps, p99_latency_ms, query_count, ...}.
    """
    cmd = [
        "tpcc-mysql/tpcc_start",
        "-h", host, "-P", str(port), "-d", "tpcc",
        "-u", user, "-p", password,
        "-w", str(warehouses),
        "-c", "32",
        "-r", "10",
        "-l", str(duration_sec),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return _parse_tpcc_output(proc.stdout)


def run_sysbench(host: str, port: int, user: str, password: str,
                 db: str = "sbtest", threads: int = 16,
                 duration_sec: int = 60) -> dict:
    cmd = [
        "sysbench", "oltp_read_write",
        f"--mysql-host={host}", f"--mysql-port={port}",
        f"--mysql-user={user}", f"--mysql-password={password}",
        f"--mysql-db={db}",
        f"--threads={threads}", f"--time={duration_sec}",
        "--report-interval=10", "run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return _parse_sysbench_output(proc.stdout)


def _parse_tpcc_output(stdout: str) -> dict:  # pragma: no cover
    raise NotImplementedError(
        "Wire to tpcc-mysql output. See README for a worked example."
    )


def _parse_sysbench_output(stdout: str) -> dict:  # pragma: no cover
    raise NotImplementedError("Wire to sysbench output.")


# ---------------------------------------------------------------------- #
# Synthetic evaluator (no DBMS required) — used by tests + paper figures
# ---------------------------------------------------------------------- #
def make_synthetic_evaluator(
        knob_space, workload: str = "tpcc", noise_std: float = 0.03,
        seed: int = 0) -> Callable[[dict], tuple[float, float, dict]]:
    """Return an evaluator with a known non-trivial response surface.

    The surface is a smooth quadratic centred at a workload-specific
    optimum, plus weak interactions between memory and concurrency knobs.
    Cost is correlated with knob magnitudes and replay length.
    """
    rng = np.random.default_rng(seed)
    d = knob_space.dim
    optimum_u = rng.uniform(0.25, 0.75, size=d)  # knob optimum in unit cube
    # Workload-specific scale and noise factors:
    workload_params = {
        "tpcc":     {"peak_tps": 10_000, "base_cost": 0.0028, "lat_mode": False},
        "tpch":     {"peak_tps":    180, "base_cost": 0.0064, "lat_mode": True},
        "sysbench": {"peak_tps":  9_500, "base_cost": 0.0024, "lat_mode": False},
    }
    wp = workload_params.get(workload, workload_params["tpcc"])
    A = rng.uniform(0.3, 0.8, size=(d, d))  # interaction matrix
    A = (A + A.T) / 2.0  # symmetric

    def evaluator(config: dict) -> tuple[float, float, dict]:
        u = knob_space.from_config(config)
        delta = u - optimum_u
        quad = float(delta @ A @ delta)  # always >= 0
        # Performance: smooth bell around optimum + noise
        perf_norm = math.exp(-2.0 * quad)
        perf = wp["peak_tps"] * perf_norm * (1.0 + rng.normal(0, noise_std))
        # For latency workloads, invert sign — the optimiser is configured
        # with `minimise=True` in that branch.
        if wp["lat_mode"]:
            perf = 200.0 + (1.0 - perf_norm) * 800.0  # ms

        # Cost: dominated by replay time, weak knob dependence.
        knob_mag = float(np.linalg.norm(u - 0.5))
        cost_usd = wp["base_cost"] * (1.0 + 0.4 * knob_mag) * \
                   max(0.1, rng.lognormal(0, 0.08))

        snapshot = {
            "workload_features": _workload_features_for(workload),
        }
        return float(perf), float(cost_usd), snapshot

    return evaluator


def _workload_features_for(workload: str) -> dict:
    """Plausible workload feature vector for the cost proxy."""
    if workload == "tpcc":
        return {"query_count": 1200, "avg_rows_examined": 18,
                "select_ratio": 0.55, "write_ratio": 0.40,
                "join_depth": 1.0, "index_usage_ratio": 0.95}
    if workload == "tpch":
        return {"query_count": 80, "avg_rows_examined": 1_200_000,
                "select_ratio": 0.95, "write_ratio": 0.02,
                "join_depth": 4.0, "index_usage_ratio": 0.6}
    return {"query_count": 1800, "avg_rows_examined": 120,
            "select_ratio": 0.70, "write_ratio": 0.25,
            "join_depth": 0.5, "index_usage_ratio": 0.90}
