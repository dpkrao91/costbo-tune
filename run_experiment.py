"""
costbo-tune.run_experiment
==========================

End-to-end experiment driver. Combines all subsystems:

    1. Load knob space from JSON.
    2. Load/train CostProxy from profiling CSV.
    3. Build evaluator (synthetic by default; live DB if --live).
    4. Run CostBOOptimizer with config-specified β.
    5. Dump CSV log + best-config JSON.

Examples
--------
# End-to-end synthetic run (no DBMS required) — used in CI / paper figures.
python run_experiment.py --config config.yaml --synthetic --workload tpcc

# β-sweep producing the Pareto frontier figure.
python run_experiment.py --beta-sweep 0.0,0.2,0.4,0.5,0.6,0.8,1.0 --synthetic

# Live experiment against MySQL configured in config.yaml.
python run_experiment.py --config config.yaml --live --workload tpcc
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Make local imports work whether run as script or module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cost_model.cost_proxy import CostProxy, FEATURE_COLUMNS
from cost_model.profiler import generate_synthetic_profile_dataset
from costbo.optimizer import (
    CostBOOptimizer, OptimizerConfig, KnobSpace, KnobSpec,
)
from warm_start.retriever import WarmStartRetriever
from benchmarks.runner import make_synthetic_evaluator


def load_knob_space(json_path: str) -> KnobSpace:
    with open(json_path) as f:
        spec = json.load(f)
    return KnobSpace([
        KnobSpec(name=k["name"], low=float(k["low"]), high=float(k["high"]),
                 log_scale=bool(k.get("log_scale", False)))
        for k in spec["knobs"]
    ])


def get_or_train_cost_proxy(model_path: str, training_csv: str,
                            retrain: bool = False,
                            verbose: bool = True) -> CostProxy:
    if not retrain and os.path.exists(model_path):
        if verbose:
            print(f"[cost_proxy] loading {model_path}")
        return CostProxy.load(model_path)

    if not os.path.exists(training_csv):
        if verbose:
            print(f"[cost_proxy] no training CSV at {training_csv} — "
                  f"generating synthetic profiling dataset.")
        df = generate_synthetic_profile_dataset(n_rows=2500, seed=0)
        os.makedirs(os.path.dirname(training_csv), exist_ok=True)
        df.to_csv(training_csv, index=False)
    else:
        df = pd.read_csv(training_csv)

    X = df[list(FEATURE_COLUMNS)]
    y = df["cost_usd"].values
    proxy = CostProxy()
    metrics = proxy.cross_validate(X, y, n_splits=5)
    if verbose:
        print(f"[cost_proxy] CV: R^2={metrics.mean_r2:.3f} "
              f"(±{metrics.std_r2:.3f})  MAE=${metrics.mean_mae_usd:.4f}")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    proxy.save(model_path)
    return proxy


def run_single(config: dict, beta: float, synthetic: bool,
               workload: str, log_path: str) -> dict:
    knob_space_path = (config["paths"].get("mysql_knobs")
                       if config["database"]["type"] == "mysql"
                       else config["paths"].get("pg_knobs"))
    knob_space = load_knob_space(knob_space_path)

    proxy = get_or_train_cost_proxy(
        config["cost_proxy"]["model_path"],
        config["cost_proxy"]["training_data"],
        retrain=config["cost_proxy"].get("retrain", False),
    )

    retriever = None
    if config["warm_start"]["enabled"]:
        retriever = WarmStartRetriever(
            db_path=config["warm_start"]["db_path"])

    if synthetic:
        evaluator = make_synthetic_evaluator(
            knob_space, workload=workload, seed=config["tuning"]["random_state"]
        )
    else:
        raise NotImplementedError(
            "Live evaluator is wired in benchmarks/runner.py — "
            "see run_tpcc / run_sysbench. Set --synthetic to run end-to-end."
        )

    opt_cfg = OptimizerConfig(
        budget_usd=config["tuning"]["budget_usd"],
        max_iterations=config["tuning"]["max_iterations"],
        beta=beta,
        warm_start_k=config["tuning"]["warm_start_k"],
        n_init=config["tuning"]["n_init"],
        n_candidates=config["tuning"]["n_candidates"],
        minimise=config["tuning"]["minimise"],
        random_state=config["tuning"]["random_state"],
        log_path=log_path,
    )
    opt = CostBOOptimizer(
        knob_space=knob_space, evaluator=evaluator,
        cost_proxy=proxy, retriever=retriever,
        env_features={"vcpu_count": config["instance"]["vcpu_count"],
                      "memory_gb": config["instance"]["memory_gb"]},
        config=opt_cfg,
    )
    return opt.run()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CostBO-Tune experiment driver")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--synthetic", action="store_true",
                   help="use synthetic evaluator (no DBMS required)")
    p.add_argument("--live", action="store_true",
                   help="use live DBMS evaluator (sysbench/tpcc-mysql)")
    p.add_argument("--workload", default=None,
                   help="override config workload (tpcc/tpch/sysbench)")
    p.add_argument("--beta", type=float, default=None,
                   help="override config beta")
    p.add_argument("--beta-sweep", default=None,
                   help="comma-separated betas for full Pareto sweep")
    p.add_argument("--out-dir", default="runs",
                   help="directory for run CSVs and result summaries")
    args = p.parse_args(argv)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config.setdefault("paths", {})
    config["paths"].setdefault("mysql_knobs", "knob_space/mysql_knobs.json")
    config["paths"].setdefault("pg_knobs",    "knob_space/pg_knobs.json")
    if args.workload:
        config["tuning"]["workload"] = args.workload

    workload = config["tuning"]["workload"]
    synthetic = args.synthetic or not args.live
    os.makedirs(args.out_dir, exist_ok=True)

    if args.beta_sweep:
        betas = [float(b) for b in args.beta_sweep.split(",")]
        results = []
        for b in betas:
            log_path = os.path.join(args.out_dir,
                                    f"run_beta_{b:.2f}_{workload}.csv")
            if os.path.exists(log_path):
                os.remove(log_path)
            print(f"\n[beta_sweep] β = {b}")
            r = run_single(config, beta=b, synthetic=synthetic,
                            workload=workload, log_path=log_path)
            r["beta"] = b
            results.append(r)
        out = os.path.join(args.out_dir, f"sweep_{workload}.json")
        with open(out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n[beta_sweep] wrote {out}")
        return 0

    beta = args.beta if args.beta is not None else config["tuning"]["beta"]
    log_path = os.path.join(args.out_dir,
                            f"run_beta_{beta:.2f}_{workload}.csv")
    if os.path.exists(log_path):
        os.remove(log_path)
    r = run_single(config, beta=beta, synthetic=synthetic,
                   workload=workload, log_path=log_path)
    out = os.path.join(args.out_dir, f"summary_{workload}.json")
    with open(out, "w") as f:
        json.dump(r, f, indent=2, default=str)
    print(f"\n[summary] {json.dumps(r, indent=2, default=str)}")
    print(f"[summary] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
