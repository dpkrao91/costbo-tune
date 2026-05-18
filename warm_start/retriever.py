"""
costbo-tune.warm_start.retriever
================================

FAISS-backed k-NN retrieval over workload fingerprints. Returns the
top-performing historical configurations for workloads most similar to a
given fingerprint.

Storage layout:
    - FAISS IndexFlatL2 over 32-dim fingerprints (in-memory).
    - SQLite database for the persistent mapping
        fingerprint_id -> (workload_fp_bytes, knob_config_json, perf_metric)

Designed to be fast (sub-ms retrieval on 10^5 records) and trivially
serialisable.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from typing import Optional

import numpy as np

from .fingerprint import FINGERPRINT_DIM


try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


SQL_INIT = """
CREATE TABLE IF NOT EXISTS history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint   BLOB    NOT NULL,
    config_json   TEXT    NOT NULL,
    perf_metric   REAL    NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_perf ON history(perf_metric);
"""


class WarmStartRetriever:
    """In-memory FAISS index over fingerprints, backed by SQLite history.

    Notes
    -----
    * Uses `faiss.IndexFlatL2`. For history sizes beyond ~10^6 records,
      switch to `IndexIVFPQ` for an order-of-magnitude memory saving;
      30+x recall throughput is achievable but with a small accuracy hit.
    * Thread-safe via a single coarse lock — adequate for the BO loop,
      not for multi-tuner write contention.
    """

    def __init__(self, db_path: str = "warm_start/knowledge_base.db") -> None:
        if faiss is None:  # pragma: no cover
            raise ImportError(
                "faiss is required; install via `pip install faiss-cpu`"
            )
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        self.db_path = db_path
        self._lock = threading.Lock()
        self.index = faiss.IndexFlatL2(FINGERPRINT_DIM)
        self._id_to_row: list[int] = []  # FAISS row index -> DB id

        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        with self.conn:
            self.conn.executescript(SQL_INIT)
        self._reload_from_db()

    # ------------------------------------------------------------------ #
    def _reload_from_db(self) -> None:
        rows = list(self.conn.execute(
            "SELECT id, fingerprint FROM history ORDER BY id ASC"
        ))
        if not rows:
            return
        vecs = np.stack([
            np.frombuffer(fp, dtype=np.float32) for _, fp in rows
        ])
        if vecs.shape[1] != FINGERPRINT_DIM:
            raise RuntimeError(
                f"history fingerprint dim {vecs.shape[1]} != "
                f"expected {FINGERPRINT_DIM} — DB version mismatch?"
            )
        self.index.add(vecs)
        self._id_to_row = [row_id for row_id, _ in rows]

    # ------------------------------------------------------------------ #
    def add(self, fingerprint: np.ndarray, config: dict,
            performance: float) -> int:
        """Insert a new (fingerprint, config, perf) record.

        Returns the assigned `history.id`.
        """
        fingerprint = self._coerce_vec(fingerprint)
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO history (fingerprint, config_json, perf_metric) "
                "VALUES (?, ?, ?)",
                (fingerprint.tobytes(), json.dumps(config), float(performance)),
            )
            self.conn.commit()
            new_id = cur.lastrowid
            self.index.add(fingerprint.reshape(1, -1))
            self._id_to_row.append(new_id)
        return new_id

    def query(self, fingerprint: np.ndarray, k: int = 5
              ) -> list[dict]:
        """Return up to k nearest historical configurations.

        Each result is a dict {'config': ..., 'perf': ..., 'distance': ...}
        sorted ascending by L2 distance.
        """
        fingerprint = self._coerce_vec(fingerprint)
        n = self.index.ntotal
        if n == 0:
            return []
        k_eff = min(k, n)
        distances, faiss_idxs = self.index.search(
            fingerprint.reshape(1, -1), k_eff
        )
        results: list[dict] = []
        for d, fi in zip(distances[0], faiss_idxs[0]):
            if fi < 0:
                continue
            db_id = self._id_to_row[fi]
            row = self.conn.execute(
                "SELECT config_json, perf_metric FROM history WHERE id = ?",
                (db_id,),
            ).fetchone()
            if row is None:
                continue
            cfg_json, perf = row
            results.append({
                "config": json.loads(cfg_json),
                "perf": float(perf),
                "distance": float(d),
                "db_id": db_id,
            })
        return results

    def top_k_by_performance(self, fingerprint: np.ndarray,
                             candidate_k: int = 20, top_k: int = 5
                             ) -> list[dict]:
        """Retrieve k most-similar workloads, then return the top-k by
        performance among them. Useful for warm-starting the GP with
        configs that are both *similar in workload* and *historically good*.
        """
        candidates = self.query(fingerprint, k=candidate_k)
        candidates.sort(key=lambda r: r["perf"], reverse=True)
        return candidates[:top_k]

    def size(self) -> int:
        return self.index.ntotal

    # ------------------------------------------------------------------ #
    def _coerce_vec(self, fp: np.ndarray) -> np.ndarray:
        arr = np.asarray(fp, dtype=np.float32).reshape(-1)
        if arr.size != FINGERPRINT_DIM:
            raise ValueError(
                f"fingerprint dim {arr.size} != expected {FINGERPRINT_DIM}"
            )
        return arr

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self) -> "WarmStartRetriever":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
