"""
costbo-tune.warm_start.fingerprint
==================================

32-dimensional workload fingerprint vector. Captures query-level and
system-level characteristics; L2-normalised so cosine and Euclidean
distance coincide on the unit hypersphere.

Fingerprint layout (indices, 0-based):

    [0]    SELECT ratio                  query-type
    [1]    INSERT ratio                  query-type
    [2]    UPDATE ratio                  query-type
    [3]    DELETE ratio                  query-type
    [4]    join ratio                    query-type sub
    [5]    aggregate ratio               query-type sub
    [6]    point-lookup ratio            query-type sub
    [7]    transactional ratio           query-type sub
    [8]    DDL ratio                     query-type sub
    [9]    other ratio                   query-type sub

    [10..14]  rows-examined 5 quantiles  distribution
    [15..19]  join-depth 5 quantiles     distribution
    [20..24]  predicate-selectivity 5 q  distribution

    [25]   buffer hit ratio              system
    [26]   I/O wait %                    system
    [27]   CPU util %                    system
    [28]   active connections (normed)   system
    [29]   table count (normed)          system
    [30]   avg query latency ms (normed) system
    [31]   QPS (normed)                  system
"""

from __future__ import annotations

import numpy as np
from collections import Counter
from typing import Iterable


FINGERPRINT_DIM: int = 32


def _quantiles_5(values: Iterable[float]) -> list[float]:
    """Return five quantile points: q10, q25, q50, q75, q90.

    Empty input is converted to all zeros so the fingerprint is
    well-defined even on degenerate workloads.
    """
    arr = np.fromiter(values, dtype=float)
    if arr.size == 0:
        return [0.0] * 5
    qs = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return qs.tolist()


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def build_fingerprint(query_log: list[dict], sys_metrics: dict
                      ) -> np.ndarray:
    """Build a 32-dim fingerprint vector from raw inputs.

    Parameters
    ----------
    query_log : list of dicts, each with at least
        {'type': str in {SELECT,INSERT,UPDATE,DELETE,DDL,OTHER},
         'rows_examined': int,
         'join_depth': int,
         'selectivity': float in [0,1],
         'is_join': bool,
         'is_aggregate': bool,
         'is_point_lookup': bool,
         'is_transactional': bool}
    sys_metrics : dict with keys
        {'buffer_hit_ratio', 'io_wait_pct', 'cpu_util',
         'connections_active', 'table_count', 'avg_query_ms', 'qps'}

    Returns
    -------
    32-dim L2-normalised float32 ndarray (suitable for FAISS).
    """
    total = max(len(query_log), 1)
    types = Counter(q.get("type", "OTHER").upper() for q in query_log)
    join_count       = sum(1 for q in query_log if q.get("is_join"))
    agg_count        = sum(1 for q in query_log if q.get("is_aggregate"))
    point_count      = sum(1 for q in query_log if q.get("is_point_lookup"))
    txn_count        = sum(1 for q in query_log if q.get("is_transactional"))
    ddl_count        = types.get("DDL", 0)
    other_count      = sum(types[t] for t in types
                           if t not in ("SELECT", "INSERT", "UPDATE",
                                        "DELETE", "DDL"))

    # [0..9] query-type ratios
    fp = [
        _safe_div(types["SELECT"], total),
        _safe_div(types["INSERT"], total),
        _safe_div(types["UPDATE"], total),
        _safe_div(types["DELETE"], total),
        _safe_div(join_count, total),
        _safe_div(agg_count, total),
        _safe_div(point_count, total),
        _safe_div(txn_count, total),
        _safe_div(ddl_count, total),
        _safe_div(other_count, total),
    ]

    # [10..24] distribution quantiles
    fp.extend(_quantiles_5(q.get("rows_examined", 0) for q in query_log))
    fp.extend(_quantiles_5(q.get("join_depth", 0)    for q in query_log))
    fp.extend(_quantiles_5(q.get("selectivity", 0.0) for q in query_log))

    # [25..31] system metrics (normalised onto comparable scales)
    fp.append(float(sys_metrics.get("buffer_hit_ratio", 0.0)))
    fp.append(float(sys_metrics.get("io_wait_pct", 0.0)) / 100.0)
    fp.append(float(sys_metrics.get("cpu_util", 0.0)) / 100.0)
    fp.append(float(sys_metrics.get("connections_active", 0)) / 1000.0)
    fp.append(float(sys_metrics.get("table_count", 0)) / 10000.0)
    fp.append(float(sys_metrics.get("avg_query_ms", 0.0)) / 1000.0)
    fp.append(float(sys_metrics.get("qps", 0.0)) / 10000.0)

    arr = np.asarray(fp, dtype=np.float32)
    assert arr.size == FINGERPRINT_DIM, (
        f"fingerprint dim {arr.size} != {FINGERPRINT_DIM}"
    )

    # L2 normalise — cosine and Euclidean distance coincide on unit sphere.
    norm = np.linalg.norm(arr) + 1e-8
    return arr / norm
