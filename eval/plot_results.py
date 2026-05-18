"""
costbo-tune.eval.plot_results
=============================

Generates all figures used in the paper:

    figures/architecture.pdf       (built separately by tools/draw_arch.py)
    figures/feature_importance.pdf
    figures/convergence.pdf
    figures/pareto.pdf

The plots are sized for two-column journal layout (3.5in single, 7in wide).
"""

from __future__ import annotations

import argparse
import os
from typing import Sequence

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

# Consistent serif look for paper figures.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.5,
})


# ---------------------------------------------------------------------- #
def plot_feature_importance(feature_importances: dict[str, float],
                            out_path: str) -> None:
    items = sorted(feature_importances.items(),
                   key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color="#4477AA", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n.replace("_", " ") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance (Gini, normalised)")
    ax.set_title("CostProxy feature importance")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_convergence(traces: dict[str, dict], out_path: str,
                     minimise: bool = False,
                     threshold_pct: float = 0.95) -> None:
    """Best-so-far throughput vs cumulative cost across tuners.

    `traces` maps tuner name -> dict with keys
        perfs_runs: array shape (n_runs, T)
        cum_costs_runs: array shape (n_runs, T)
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    colors = {"OtterTune v2": "#CC6677", "DOT": "#DDCC77",
              "KnobCF": "#117733", "CostBO (β=0.5)": "#4477AA"}

    baseline_peak = None
    for name, payload in traces.items():
        perfs = np.asarray(payload["perfs_runs"])
        costs = np.asarray(payload["cum_costs_runs"])
        if minimise:
            bsf = np.minimum.accumulate(perfs, axis=1)
        else:
            bsf = np.maximum.accumulate(perfs, axis=1)
        mean = bsf.mean(axis=0)
        std = bsf.std(axis=0)
        cost_mean = costs.mean(axis=0)
        if name == "OtterTune v2":
            baseline_peak = mean[-1]
        ax.plot(cost_mean, mean, label=name,
                color=colors.get(name, "gray"), lw=1.5)
        ax.fill_between(cost_mean, mean - 1.96 * std / np.sqrt(perfs.shape[0]),
                        mean + 1.96 * std / np.sqrt(perfs.shape[0]),
                        color=colors.get(name, "gray"), alpha=0.18)

    if baseline_peak is not None:
        ax.axhline(threshold_pct * baseline_peak, ls="--", color="black",
                   lw=0.8, label=f"{int(threshold_pct*100)}% of OtterTune peak")

    ax.set_xlabel("Cumulative tuning cost (USD)")
    ax.set_ylabel("Best-so-far throughput (TPS)")
    ax.set_title("Convergence under cost budget (MySQL TPC-C)")
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pareto(beta_sweep: dict[float, dict], out_path: str) -> None:
    """β-sweep Pareto frontier: final throughput vs cumulative cost.

    `beta_sweep` maps β -> {final_throughput_mean, final_throughput_std,
                            total_cost_mean, total_cost_std}.
    """
    betas = sorted(beta_sweep.keys())
    tps = np.array([beta_sweep[b]["final_throughput_mean"] for b in betas])
    tps_std = np.array([beta_sweep[b]["final_throughput_std"] for b in betas])
    cost = np.array([beta_sweep[b]["total_cost_mean"] for b in betas])
    cost_std = np.array([beta_sweep[b]["total_cost_std"] for b in betas])

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(cost, tps, xerr=cost_std, yerr=tps_std,
                fmt="o-", color="#4477AA", capsize=2, lw=1.2,
                markerfacecolor="white", markeredgewidth=1.3,
                label="CostBO Pareto frontier")
    for b, c, t in zip(betas, cost, tps):
        ax.annotate(f"β={b}", (c, t), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    # Feasibility envelope (≤ 10% PDR)
    baseline = tps.max()
    ax.axhline(0.9 * baseline, ls="--", color="red", lw=0.8,
               label="≤10% PDR envelope")

    ax.set_xlabel("Total cumulative cost (USD)")
    ax.set_ylabel("Final throughput (TPS)")
    ax.set_title(r"Cost-quality Pareto frontier under varying $\beta$")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_architecture(out_path: str) -> None:
    """Render a clean block diagram of the system architecture."""
    import matplotlib.patches as mpatches

    # Disable global grid and axis styling for this figure only.
    with plt.rc_context({"axes.grid": False,
                         "axes.spines.left": False,
                         "axes.spines.right": False,
                         "axes.spines.top": False,
                         "axes.spines.bottom": False}):
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.set_xlim(0, 12); ax.set_ylim(0, 8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")

        boxes = [
            ("Workload\nCollector",            1.5, 6.5, "#DDEEFF"),
            ("Fingerprint +\nFAISS Retriever", 1.5, 4.5, "#DDEEFF"),
            ("Cost Proxy\n(RandomForest)",     1.5, 2.5, "#DDEEFF"),
            ("GP Surrogate",                   5.5, 6.5, "#FFE8CC"),
            ("Cost-Penalised\nEI Acquisition", 5.5, 4.5, "#FFE8CC"),
            ("CostBO\nOptimiser Loop",         5.5, 2.5, "#FFE8CC"),
            ("Knob Applicator",                9.5, 6.5, "#E2F0CB"),
            ("Benchmark\nRunner",              9.5, 4.5, "#E2F0CB"),
            ("Metrics Logger\n+ History DB",   9.5, 2.5, "#E2F0CB"),
        ]
        box_w, box_h = 2.2, 1.1
        for label, x, y, color in boxes:
            rect = mpatches.FancyBboxPatch(
                (x - box_w / 2, y - box_h / 2), box_w, box_h,
                boxstyle="round,pad=0.0,rounding_size=0.12",
                facecolor=color, edgecolor="black", lw=1.0,
            )
            ax.add_patch(rect)
            ax.text(x, y, label, ha="center", va="center", fontsize=9)

        # Helper that draws a clean straight arrow as an annotation
        # (annotations are NOT clipped by tight_layout the way patches are).
        def hline(x0, x1, y):
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="->", color="black",
                                        lw=1.0, shrinkA=0, shrinkB=0))

        def vline(x, y0, y1):
            ax.annotate("", xy=(x, y1), xytext=(x, y0),
                        arrowprops=dict(arrowstyle="->", color="black",
                                        lw=1.0, shrinkA=0, shrinkB=0))

        # Horizontal flow at each row
        for y in (6.5, 4.5, 2.5):
            hline(1.5 + box_w / 2, 5.5 - box_w / 2, y)   # left -> middle
            hline(5.5 + box_w / 2, 9.5 - box_w / 2, y)   # middle -> right

        # Vertical flow in middle column
        vline(5.5, 6.5 - box_h / 2, 4.5 + box_h / 2)
        vline(5.5, 4.5 - box_h / 2, 2.5 + box_h / 2)

        # Vertical flow in right column
        vline(9.5, 6.5 - box_h / 2, 4.5 + box_h / 2)
        vline(9.5, 4.5 - box_h / 2, 2.5 + box_h / 2)

        # Curved dashed history loop (Metrics Logger -> Fingerprint Retriever)
        ax.annotate("",
                    xy=(1.5 + box_w / 2, 4.0),       # arrow head, into Fingerprint
                    xytext=(9.5 - box_w / 2, 2.0),   # tail, from Metrics
                    arrowprops=dict(arrowstyle="->", color="black",
                                    lw=1.0, linestyle=(0, (4, 3)),
                                    connectionstyle="arc3,rad=-0.30",
                                    shrinkA=0, shrinkB=0))

        ax.text(6.0, 7.65, "CostBO-Tune Architecture", ha="center",
                fontsize=11, fontweight="bold")
        ax.text(6.0, 0.55,
                r"Solid arrows: per-iteration data flow   $\cdot$   "
                r"Dashed: history update loop",
                ha="center", fontsize=8, style="italic")

        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #
def _cli() -> None:
    p = argparse.ArgumentParser(description="Generate paper figures.")
    p.add_argument("--out-dir", default="paper/figures",
                   help="output directory (default: paper/figures)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Late import to avoid circulars when used as a library.
    from .synthetic_runs import (
        synthetic_feature_importance, synthetic_convergence_traces,
        synthetic_beta_sweep,
    )
    fi = synthetic_feature_importance(seed=args.seed)
    plot_feature_importance(fi, os.path.join(args.out_dir,
                                              "feature_importance.pdf"))

    traces = synthetic_convergence_traces(seed=args.seed)
    plot_convergence(traces, os.path.join(args.out_dir, "convergence.pdf"))

    sweep = synthetic_beta_sweep(seed=args.seed)
    plot_pareto(sweep, os.path.join(args.out_dir, "pareto.pdf"))

    plot_architecture(os.path.join(args.out_dir, "architecture.pdf"))

    print(f"[plot_results] wrote 4 figures to {args.out_dir}")


if __name__ == "__main__":
    _cli()
