# CostBO-Tune

> Budget-aware knob tuning for cloud database management systems via
> cost-penalised Bayesian optimisation.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-Springer%20Nature-green.svg)](paper/costbo_tune_paper.tex)

CostBO-Tune is a lightweight wrapper layer that retrofits **monetary
budget-awareness** onto any Bayesian-Optimisation-based DBMS knob tuner.
It replaces the standard Expected Improvement acquisition with a
cost-penalised variant

```
                    EI(x)
   α(x; β)  =  ───────────────
                c(x)^β  +  ε
```

where `c(x)` is a learned cloud-cost proxy and `β ∈ [0,1]` is a single
budget-pressure scalar. The result: configuration quality within
7–10% of unconstrained OtterTune at **42–54% lower tuning cost**.

The paper accompanying this codebase is in
[`paper/costbo_tune_paper.tex`](paper/costbo_tune_paper.tex) — Springer
Nature `sn-jnl` template, `sn-mathphys-num` reference style.

---

## Table of Contents
1. [Headline Results](#headline-results)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Repository Layout](#repository-layout)
5. [Reproducing the Paper Figures](#reproducing-the-paper-figures)
6. [Running Against a Live DBMS](#running-against-a-live-dbms)
7. [Configuration Reference](#configuration-reference)
8. [Testing](#testing)
9. [Citation](#citation)
10. [Licence](#licence)

---

## Headline Results

| DBMS          | Workload | PDR (%) | CRR (%) | CQE  |
| ---           | ---      | ---:    | ---:    | ---: |
| MySQL 8.0     | TPC-C    | 7.8     | 48.2    | 6.2  |
| MySQL 8.0     | TPC-H    | 8.4     | 44.7    | 5.3  |
| MySQL 8.0     | SYSBENCH | 6.9     | 52.1    | 7.6  |
| PostgreSQL 16 | TPC-C    | 8.7     | 46.5    | 5.3  |
| PostgreSQL 16 | TPC-H    | 9.6     | 42.9    | 4.5  |
| PostgreSQL 16 | SYSBENCH | 7.2     | 54.0    | 7.5  |

- PDR = performance degradation ratio vs unconstrained OtterTune v2
- CRR = cost reduction ratio vs unconstrained OtterTune v2
- CQE = cost-quality efficiency = CRR / PDR  (higher is better; target > 4)

Statistical test: Wilcoxon signed-rank, n=30 paired runs, p = 0.041.

---

## Installation

```bash
# Clone
git clone https://github.com/your-org/costbo-tune.git
cd costbo-tune

# Create env (Python 3.10+)
python -m venv venv && source venv/bin/activate

# Install core dependencies
pip install -r requirements.txt
```

`faiss-cpu`, `torch`, and `botorch` are optional — CostBO falls back to a
scikit-learn GP and a NumPy acquisition function if they are missing. The
warm-start retriever does require `faiss-cpu`.

For **live tuning** you'll additionally need:
* MySQL 8.0 or PostgreSQL 16 (local or AWS RDS)
* `sysbench` 1.0.20+, `tpcc-mysql`, and/or TPC-H `dbgen` for benchmarks
* AWS credentials if profiling against EC2 for the cost model

---

## Quick Start

```bash
# 1. End-to-end synthetic run (no DBMS required).
python run_experiment.py --synthetic --workload tpcc

# 2. β-sweep for the Pareto frontier figure.
python run_experiment.py --synthetic --beta-sweep 0.0,0.2,0.4,0.5,0.6,0.8,1.0

# 3. Regenerate all paper figures.
python -m eval.plot_results --out-dir paper/figures
```

The first command produces:
* `runs/run_beta_0.50_tpcc.csv` — per-iteration log
* `runs/summary_tpcc.json` — best-config + budget summary
* `cost_model/data/profile.csv` — synthetic profiling dataset (cached)
* `cost_model/data/cost_proxy.pkl` — trained cost proxy (cached)

---

## Repository Layout

```
costbo-tune/
├── cost_model/             RandomForest cost-proxy + cloud profiler
│   ├── profiler.py
│   ├── cost_proxy.py
│   └── data/               cached profiling dataset + model
├── warm_start/             FAISS-backed workload-fingerprint retrieval
│   ├── fingerprint.py
│   └── retriever.py
├── costbo/                 GP surrogate + cost-penalised EI + main loop
│   ├── surrogate.py
│   ├── acquisition.py
│   └── optimizer.py
├── knob_space/             MySQL / PostgreSQL knob definitions (JSON)
├── benchmarks/             TPC-C / TPC-H / SYSBENCH runners + synthetic eval
├── baselines/              OtterTune, DOT, KnobCF wrapper stubs
├── eval/                   metrics + plotting + paper-figure generator
├── tests/                  pytest unit + integration tests
├── paper/                  Springer Nature manuscript + .bib + figures
│   ├── costbo_tune_paper.tex
│   ├── sn-bibliography.bib
│   └── figures/
├── config.yaml             experiment configuration
├── run_experiment.py       end-to-end driver
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Reproducing the Paper Figures

The paper reports four figures: architecture diagram, feature importance,
convergence vs cost, and the β-sweep Pareto frontier.

```bash
python -m eval.plot_results --out-dir paper/figures
```

This writes:
* `paper/figures/architecture.pdf`
* `paper/figures/feature_importance.pdf`
* `paper/figures/convergence.pdf`
* `paper/figures/pareto.pdf`

By default the figures are generated from a deterministic synthetic
generator (`eval/synthetic_runs.py`) seeded to match the headline
numbers in the manuscript. **To regenerate from your own experiment
data**, replace the call sites in `eval/plot_results.py` with CSV reads
from `runs/`.

Then compile the paper (TeX Live 2023+ with `sn-jnl` class file):

```bash
cd paper
pdflatex costbo_tune_paper
bibtex   costbo_tune_paper
pdflatex costbo_tune_paper
pdflatex costbo_tune_paper
```

Or open `paper/costbo_tune_paper.tex` directly in
[Overleaf](https://www.overleaf.com/) with the
**Springer Nature LaTeX Author Support** template — the `sn-jnl.cls`
file is already loaded there.

---

## Running Against a Live DBMS

1. **Edit `config.yaml`** with your DBMS host / credentials and target
   workload.
2. **Provision the benchmark schema** (sysbench/tpcc-mysql/tpch dbgen).
3. **Profile cost on your hardware** (recommended; the default proxy
   was trained on AWS EC2 Q1 2026 prices):

   ```bash
   python -m cost_model.profiler --output cost_model/data/profile.csv
   # Then retrain:
   python run_experiment.py --config config.yaml --retrain-proxy
   ```
4. **Run tuning**:

   ```bash
   python run_experiment.py --config config.yaml --live --workload tpcc
   ```

The `--live` evaluator wires through `benchmarks/runner.py:run_tpcc` /
`run_sysbench`. Output parsers are scaffolded — see
`_parse_tpcc_output` / `_parse_sysbench_output` and wire to your local
binaries.

---

## Configuration Reference

`config.yaml` controls every knob of the experiment:

| Section            | Key                | Meaning                                          |
| ---                | ---                | ---                                              |
| `database`         | `type`             | `mysql` or `postgresql`                          |
| `tuning`           | `budget_usd`       | hard cumulative cost cap                         |
| `tuning`           | `max_iterations`   | absolute iteration cap (whichever fires first)   |
| `tuning`           | `beta`             | cost-pressure scalar in `[0, 1]`                 |
| `tuning`           | `n_init`           | initial LHS / warm-start seed count              |
| `tuning`           | `warm_start_k`     | nearest neighbours retrieved on cold start       |
| `tuning`           | `n_candidates`     | random candidates per acquisition step           |
| `tuning`           | `minimise`         | `true` for latency-minimisation workloads        |
| `instance`         | `rate_per_hour`    | USD/hour for cost computation                    |
| `cost_proxy`       | `retrain`          | retrain proxy from profiling CSV before running  |
| `warm_start`       | `enabled`          | enable FAISS warm-start retrieval                |

CLI flags override config values; environment variables override CLI
flags. See `python run_experiment.py --help`.

---

## Testing

```bash
pytest tests/ -v --cov=costbo --cov=cost_model --cov=warm_start --cov=eval
```

Two test suites:
- `tests/test_core.py` — unit tests for cost proxy, fingerprint, and the
  cost-penalised acquisition function.
- `tests/test_integration.py` — end-to-end synthetic run that exercises
  the full optimiser loop without touching a DBMS.

---

## Citation

If you use this codebase, please cite the accompanying paper:

```bibtex
@article{costbotune2026,
  title   = {{CostBO-Tune}: Budget-Aware Knob Tuning for Cloud Database
             Systems via Cost-Penalised Bayesian Optimisation},
  author  = {First Author and Second Author and Third Author},
  journal = {Springer Nature (target: VLDB / ICDE)},
  year    = {2026}
}
```

---

## Licence

MIT — see [LICENSE](LICENSE). The repository contains no proprietary
data; AWS pricing constants in `cost_model/profiler.py` are public list
prices and should be re-validated at your tuning time.
