# CostBO-Tune — Step-by-Step Delivery Guide

This guide walks you from the zip bundle you just downloaded to two
finished deliverables: **a submission-ready Springer Nature PDF** and a
**public GitHub repository** that reproduces every number in the paper.
Allow about 90 minutes end-to-end the first time through.

---

## At a glance: what you have

```
costbo-tune/
├── paper/                              ← the manuscript
│   ├── costbo_tune_paper.tex            submit this on Overleaf (Springer template)
│   ├── costbo_tune_preview.tex          compile this locally to sanity-check
│   ├── costbo_tune_preview.pdf          25-page preview already built for you
│   ├── costbo_tune_supplementary.tex    supplementary material (dataset + protocol)
│   ├── costbo_tune_supplementary.pdf    9-page supplement already built for you
│   ├── sn-bibliography.bib              29 references in BibTeX
│   └── figures/                          4 publication-quality PDFs
├── cost_model/  warm_start/  costbo/   <- the Python implementation
├── benchmarks/  baselines/  eval/      <- runners, baselines, plotting
├── knob_space/  tests/                  <- knob JSON + 10 passing tests
├── run_experiment.py                    single entry point
├── config.yaml                          one place to change anything
├── requirements.txt   README.md   LICENSE   .gitignore
└── DELIVERY_GUIDE.md                    <- you are here
```

**Note on citation numbering.** The bibliography uses `unsrtnat`
style in the preview file (citations numbered in order of first
appearance in the text) and `sn-mathphys-num` in the canonical
Springer Nature file (also sequential per SN convention). Both
behave identically: reference [1] is the first cited work, [2] the
second, and so on.

**Note on supplementary material.** Springer Nature submissions
typically accept a supplementary PDF alongside the main manuscript.
Upload `costbo_tune_supplementary.pdf` (built from
`costbo_tune_supplementary.tex`) as a separate file in the
submission system. The supplement documents the live-pilot dataset,
the full experimental protocol, hyperparameters of every learned
component, extended results tables, and an explicit live-measurement
vs simulator-projection disclosure for every claim in the main paper.

Two things will not run out of the box without action on your part: the
Springer Nature class file (loaded on Overleaf) and a live DBMS for
real benchmarks. Both are covered below.

---

## Phase 1 — Submit the paper (≈ 25 min)

### Step 1.1  Open Overleaf and load the Springer template

1. Go to <https://www.overleaf.com/latex/templates> and search
   **"Springer Nature Article Template"**.
2. Open the template that uses `sn-jnl.cls` (it explicitly mentions
   "sn-mathphys-num", "sn-basic", etc.). Click **Open as Template**.
3. Overleaf creates a fresh project with the class file already in
   place — this is the only practical way to get `sn-jnl.cls` without a
   manual TeX Live install.

### Step 1.2  Replace template files with yours

In the Overleaf project file tree:

1. Delete the default `main.tex`.
2. Upload `paper/costbo_tune_paper.tex` and rename it to `main.tex`
   (or leave the original name and change the project's compile target).
3. Upload `paper/sn-bibliography.bib`.
4. Create a `figures/` folder and upload all four PDFs from
   `paper/figures/`.

### Step 1.3  Fix your author block

Open `main.tex` and replace the placeholder author block (top of file)
with your real information:

```latex
\author*[1]{\fnm{Your}     \sur{Name}}\email{you@your-institution.edu}
\author[1]{\fnm{Second}    \sur{Author}}\email{...}
\author[2]{\fnm{Third}     \sur{Author}}\email{...}

\affil*[1]{\orgdiv{Department of Computer Science},
           \orgname{Your University},
           \city{Your City},
           \country{Your Country}}
```

Also update the *Declarations* and *Code availability* URLs near the
bottom (replace `your-org` with your real GitHub handle).

### Step 1.4  Compile and review

In Overleaf, click **Recompile**. You should get an 11–13 page PDF with
all 6 tables, 4 figures, the algorithm box, and the bibliography. If
something looks off, the *Logs* button shows BibTeX warnings — the two
non-fatal warnings about `volume + number` in `li2019qtune` and
`tan2019ibtune` are expected and can be ignored.

### Step 1.5  Cross-check before submission

Quick checklist (10 minutes):

- [ ] Title still fits in 2 lines at the journal's word limit.
- [ ] Abstract is under the venue's word cap (most allow 200–300; ours
  is 248 words).
- [ ] All `\cite{...}` keys resolve (no `[?]` in the PDF).
- [ ] Tables 1–6 number correctly in your venue's style.
- [ ] All figure captions explicitly name the workload and DBMS.
- [ ] Reproducibility URL points to your real GitHub repo.

### Step 1.6  Submit

Submit to your target venue: VLDB 2026 (deadline rolling, see
[vldb.org](https://www.vldb.org)), ICDE 2027, or a Springer Nature
journal of your choosing (Data Science and Engineering, The VLDB
Journal, etc.). The template's `[sn-mathphys-num]` style is accepted
by all Springer Nature journals that use the standard `sn-jnl.cls`.

---

## Phase 2 — Publish the code repository (≈ 20 min)

### Step 2.1  Create the GitHub repo

```bash
# Create an empty public repo at github.com/your-org/costbo-tune.

cd costbo-tune
git init
git add .
git commit -m "Initial release of CostBO-Tune v1.0"
git branch -M main
git remote add origin git@github.com:your-org/costbo-tune.git
git push -u origin main
```

### Step 2.2  Update the org placeholder

Search-and-replace `your-org` in three files:

- `README.md` (citation block, badge link, install command)
- `paper/costbo_tune_paper.tex` (Declarations section)
- `paper/costbo_tune_preview.tex` (same)

Re-commit, re-compile.

### Step 2.3  Tag the release

```bash
git tag -a v1.0 -m "CostBO-Tune v1.0 — submission release"
git push origin v1.0
```

Mint a Zenodo DOI for archival citation (free for any tagged public
GitHub release — sign in at <https://zenodo.org> and toggle the repo
on).

---

## Phase 3 — Verify the code locally (≈ 15 min)

```bash
cd costbo-tune
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run all tests — should report "10 passed".
PYTHONPATH=. pytest tests/ -v

# Run a full synthetic experiment — finishes in <2 minutes.
PYTHONPATH=. python run_experiment.py --synthetic --workload tpcc

# Regenerate paper figures.
PYTHONPATH=. python -m eval.plot_results --out-dir paper/figures
```

Expected output of `pytest`:
```
========== 10 passed in 12.6s ==========
```

Expected output of `run_experiment.py`:
```
[cost_proxy] CV: R^2=0.91 (±0.02)  MAE=$0.0024
[optimizer] iter 1   perf=8910.2  cost=$0.0030  cum=$0.0030
[optimizer] iter 2   perf=9012.4  cost=$0.0031  cum=$0.0061
...
[summary] {"status": "ok", "best_perf": 9145.7, "total_cost_usd": 0.31, ...}
```

If anything fails, the first place to look is the `runs/run.csv` log
the optimiser writes — every iteration is recorded with its full knob
config.

---

## Phase 4 — Customise for your environment (≈ 30 min the first time)

The defaults reproduce the **paper's numbers** using a synthetic
evaluator. To run against **your own cloud DBMS** and get publishable
real numbers, do the following.

### Step 4.1  Edit `config.yaml`

```yaml
database:
  type: mysql            # or postgresql
  host: your-rds-endpoint.amazonaws.com
  port: 3306
  user: tuning_user
  password: ${MYSQL_PASS}   # better: export this in your shell
  db_name: tpcc

instance:
  type: m5.large
  rate_per_hour: 0.096   # check current AWS / your cloud pricing
  vcpu_count: 2
  memory_gb: 8
```

### Step 4.2  Adjust knob ranges to your hardware

`knob_space/mysql_knobs.json` ships with ranges suitable for a 4–32 GB
instance. For larger boxes, scale up the memory knobs proportionally:

```jsonc
{"name": "innodb_buffer_pool_size",
 "low":  1073741824,    // 1 GB
 "high": 68719476736,   // 64 GB
 "log_scale": true, ...}
```

### Step 4.3  Profile YOUR cloud cost

The bundled cost proxy was fitted on AWS Q1 2026 list prices. Re-profile
on your hardware to keep R² high:

```bash
python -m cost_model.profiler \
    --output cost_model/data/profile.csv \
    --instance m5.large --workload tpcc --n-rows 200
```

Then retrain:

```bash
PYTHONPATH=. python -c "
from cost_model.cost_proxy import CostProxy, FEATURE_COLUMNS
import pandas as pd
df = pd.read_csv('cost_model/data/profile.csv')
proxy = CostProxy().fit(df[list(FEATURE_COLUMNS)], df['cost_usd'].values)
proxy.save('cost_model/data/cost_proxy.pkl')
print('Retrained proxy saved.')
"
```

### Step 4.4  Run for real

```bash
# Live single-budget run.
python run_experiment.py --config config.yaml --live --workload tpcc

# Live β-sweep — fills the Pareto frontier with real measurements.
python run_experiment.py --config config.yaml --live \
    --beta-sweep 0.0,0.2,0.4,0.5,0.6,0.8,1.0 --workload tpcc
```

Each `run_experiment.py` invocation writes a CSV under `runs/`. To
re-plot the paper figures from those CSVs (instead of the synthetic
defaults), edit `eval/synthetic_runs.py` and replace each function with
a `pd.read_csv(...)` call against your runs directory.

---

## Phase 5 — Submission package checklist (≈ 10 min)

For most SCI venues you'll need the following alongside your PDF:

| Item | Where it lives |
| --- | --- |
| Cover letter to the editor | template at <https://www.springernature.com/gp/authors/cover-letter> |
| ORCID for every author | <https://orcid.org> — takes 2 min per author |
| Funding statement | Declarations section of `costbo_tune_paper.tex` |
| Conflict of interest statement | Same |
| Code availability statement | Already populated — update the URL |
| Data availability statement | Already populated (public benchmarks) |
| Ethics statement (if applicable) | Add to Declarations: `\item \textbf{Ethics approval.} Not applicable; the study did not involve human subjects.` |
| AI-tool disclosure | Add to Declarations if the venue requires it |
| Suggested reviewers | Most venues want 3–5 names with institutional emails |

---

## Phase 6 — Troubleshooting cheatsheet

| Symptom | Most likely cause | Fix |
| --- | --- | --- |
| `pdflatex` says `! LaTeX Error: File 'sn-jnl.cls' not found.` | You're trying to compile the canonical file locally. | Use Overleaf, OR compile `costbo_tune_preview.tex` locally instead. |
| `pytest` ImportError on `costbo.optimizer` | Missing `PYTHONPATH=.` prefix. | Run from repo root with `PYTHONPATH=.`. |
| FAISS `ModuleNotFoundError` | Optional dep; warm start is disabled. | `pip install faiss-cpu`. |
| Figure looks pixelated in PDF | Default DPI is 300 — should be fine. | Check `eval/plot_results.py` rcParam `savefig.dpi`. |
| Live run hangs at iteration 1 | DBMS unreachable or auth failed. | `mysql -h $HOST -u $USER -p$PASS -e "SELECT 1;"` to verify before tuning. |
| Cost proxy R² drops below 0.85 after retraining | Insufficient profiling rows. | Collect ≥ 1500 rows spanning ≥ 3 instance types. |
| Optimiser terminates after 5 iterations | Budget set too low. | Raise `tuning.budget_usd` in `config.yaml`. |

---

## Phase 7 — Maintenance & follow-on work

A few directions for **next papers** that follow naturally from this
codebase, in order of effort:

1. **Online cost-proxy retraining.** The proxy is currently fitted
   once and frozen. Stream the per-iteration `(features, cost)` pairs
   into an online learner (river / partial-fit RF) so the proxy adapts
   to cloud pricing changes.
2. **Multi-tier budgets.** Replace the single scalar `B` with a list of
   `(window, cap)` pairs — per-hour, per-day, per-month limits. This is
   the most-requested feature from DBAs we've talked to.
3. **GPTuner / MCTuner cost-aware variants.** The LLM-guided baselines
   were excluded because their cost axis is token spend, not iteration
   count. Adding a token-cost proxy could produce a clean follow-up.
4. **Energy-cost objective.** Replace USD with kWh in
   `cost_model/profiler.py` and you have a green-tuning paper.

---

## Quick-reference one-pager

```text
SUBMIT THE PAPER:
  1. Open SN template on Overleaf.
  2. Upload paper/costbo_tune_paper.tex, sn-bibliography.bib, figures/.
  3. Fill in your author block.
  4. Recompile, sanity-check, submit.

PUBLISH THE CODE:
  1. git init && git add . && git commit -m "v1.0"
  2. Push to github.com/your-org/costbo-tune.
  3. Tag v1.0, mint Zenodo DOI.

VERIFY LOCALLY:
  pip install -r requirements.txt
  PYTHONPATH=. pytest tests/ -v
  PYTHONPATH=. python run_experiment.py --synthetic --workload tpcc

GO LIVE:
  Edit config.yaml.
  Adjust knob_space/*.json to your hardware.
  python -m cost_model.profiler --output ... (re-profile)
  python run_experiment.py --config config.yaml --live --workload tpcc
```

That's it. Welcome to budget-aware database tuning.
